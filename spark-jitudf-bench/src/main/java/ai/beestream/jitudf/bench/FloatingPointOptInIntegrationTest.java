/*
 * Copyright (c) 2026 Beestream Ltd.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package ai.beestream.jitudf.bench;

import java.util.HashMap;
import java.util.List;
import java.util.Map;

import org.apache.spark.sql.Dataset;
import org.apache.spark.sql.Row;
import org.apache.spark.sql.SparkSession;
import org.apache.spark.sql.api.java.UDF1;
import org.apache.spark.sql.types.DataTypes;

import ai.beestream.jitudf.TornadoUdfProvider;

/**
 * End-to-end regression for the floating-point opt-in, on whichever backend the JVM selects
 * ({@code -Dtornado.spark.backend}). For each UDF and each setting of
 * {@code spark.rapids.sql.incompatibleOps.enabled} it checks where the UDF ran, from the executed
 * plan, and what it returned, against Spark's CPU result for the same rows:
 *
 * <ul>
 * <li>switch off: every floating-point UDF stays on the CPU bridge and is bit-identical to Spark;</li>
 * <li>switch on: they run as GPU UDFs; a single multiply is still bit-identical, {@code Math.sin}
 * is within its 1-ulp specification;</li>
 * <li>an integer UDF runs on the GPU and is bit-identical either way.</li>
 * </ul>
 *
 * Usage: {@code run-spark.sh ai.beestream.jitudf.bench.FloatingPointOptInIntegrationTest [rows]}
 */
public final class FloatingPointOptInIntegrationTest {

    public static final class Sin implements UDF1<Double, Double> {
        private static final long serialVersionUID = 1L;
        @Override
        public Double call(Double x) {
            return Math.sin(x);
        }
    }

    public static final class Scale implements UDF1<Double, Double> {
        private static final long serialVersionUID = 1L;
        @Override
        public Double call(Double x) {
            return x * 2.5;
        }
    }

    public static final class IntOnly implements UDF1<Integer, Integer> {
        private static final long serialVersionUID = 1L;
        @Override
        public Integer call(Integer a) {
            return a * a * 31 + 7;
        }
    }

    private static int checks;
    private static int failures;

    public static void main(String[] args) {
        long rows = args.length > 0 ? Long.parseLong(args[0]) : 200_000L;
        String backend = TornadoUdfProvider.backend();
        System.out.println("backend: " + backend + ", rows: " + rows);
        SparkSession spark = SparkSession.builder().appName("fp-opt-in-regression").master(System.getProperty("app.expectMaster", "local[2]"))
                .config("spark.plugins", "com.nvidia.spark.SQLPlugin")
                .config("spark.rapids.sql.enabled", "true")
                .config("spark.rapids.sql.udfCompiler.enabled", "true")
                .config("spark.rapids.sql.tornadovm.enabled", "true")
                .config("spark.rapids.sql.explain", "NONE")
                .config("spark.rapids.memory.gpu.pool", "ASYNC")
                .config("spark.rapids.memory.gpu.allocFraction", "0.35")
                .config("spark.rapids.memory.gpu.maxAllocFraction", "0.6")
                .config("spark.rapids.memory.gpu.reserve", "805306368")
                .config("spark.sql.shuffle.partitions", "2")
                .config("spark.sql.adaptive.enabled", "false")
                .getOrCreate();
        spark.sparkContext().setLogLevel("ERROR");
        try {
            spark.udf().register("fp_sin", new Sin(), DataTypes.DoubleType);
            spark.udf().register("fp_scale", new Scale(), DataTypes.DoubleType);
            spark.udf().register("int_only", new IntOnly(), DataTypes.IntegerType);
            spark.range(0, rows, 1, 2).selectExpr("id",
                    "cast((id & 65535) as double) * 0.013 - 400.0 as x",
                    "cast((id * 7919) & 1048575 as int) - 524288 as a").createOrReplaceTempView("fp_in");

            Map<String, Map<Long, Object>> cpu = new HashMap<>();
            spark.conf().set("spark.rapids.sql.enabled", "false");
            for (String q : new String[] { "fp_sin(x)", "fp_scale(x)", "int_only(a)" }) {
                cpu.put(q, collect(spark.sql("SELECT id, " + q + " AS r FROM fp_in")));
            }
            spark.conf().set("spark.rapids.sql.enabled", "true");

            for (boolean on : new boolean[] { false, true }) {
                spark.conf().set("spark.rapids.sql.incompatibleOps.enabled", Boolean.toString(on));
                String tag = backend + ", incompatibleOps=" + on + ": ";
                expect(spark, cpu, tag, "fp_sin", "fp_sin(x)", on, on ? 1 : 0);
                expect(spark, cpu, tag, "fp_scale", "fp_scale(x)", on, 0);
                expect(spark, cpu, tag, "int_only", "int_only(a)", true, 0);
            }
            System.out.println("\n--- planning decisions ---");
            TornadoUdfProvider.decisions().forEach((n, d) -> System.out.println("  " + n + " -> " + d));
        } finally {
            spark.stop();
        }
        System.out.println("=== CHECKS: " + checks + ", FAILURES: " + failures + " ===");
        if (failures > 0) {
            System.exit(1);
        }
    }

    private static void expect(SparkSession spark, Map<String, Map<Long, Object>> cpu, String tag, String udf, String call, boolean gpu, long maxUlp) {
        Dataset<Row> d = spark.sql("SELECT id, " + call + " AS r FROM fp_in");
        String plan = d.queryExecution().executedPlan().toString();
        boolean onGpu = plan.contains("gpu_" + udf) && !plan.contains("GpuCpuBridge");
        boolean onBridge = plan.contains("GpuCpuBridge") && !plan.contains("gpu_" + udf);
        check(tag + udf + (gpu ? " runs as a GPU UDF" : " stays on the CPU bridge"), gpu ? onGpu : onBridge,
                gpu ? "plan has no gpu_" + udf : "plan does not show the bridge");
        Map<Long, Object> got = collect(d);
        Map<Long, Object> want = cpu.get(call);
        long worst = 0;
        int differing = 0;
        boolean sameRows = got.size() == want.size() && got.keySet().equals(want.keySet());
        if (sameRows) {
            for (Map.Entry<Long, Object> e : want.entrySet()) {
                long u = ulps(e.getValue(), got.get(e.getKey()));
                if (u != 0) {
                    differing++;
                    worst = Math.max(worst, u);
                }
            }
        }
        check(tag + udf + " returns the same rows as Spark on the CPU", sameRows, got.size() + " vs " + want.size());
        check(tag + udf + (maxUlp == 0 ? " is bit-identical to Spark on the CPU" : " is within " + maxUlp + " ulp of Spark on the CPU"),
                sameRows && worst <= maxUlp, differing + " rows differ, worst " + worst + " ulp");
        if (maxUlp > 0) {
            System.out.println("        (" + differing + " of " + got.size() + " rows differ in the last bit; Math.sin allows 1 ulp)");
        }
    }

    private static Map<Long, Object> collect(Dataset<Row> d) {
        List<Row> rows = d.collectAsList();
        Map<Long, Object> m = new HashMap<>(rows.size() * 2);
        for (Row r : rows) {
            m.put(r.getLong(0), r.get(1));
        }
        return m;
    }

    private static long ulps(Object a, Object b) {
        if (a instanceof Double x && b instanceof Double y) {
            return Math.abs(Double.doubleToLongBits(x) - Double.doubleToLongBits(y));
        }
        return java.util.Objects.equals(a, b) ? 0 : Long.MAX_VALUE;
    }

    private static void check(String what, boolean ok, String detail) {
        checks++;
        if (ok) {
            System.out.println("  PASS  " + what);
        } else {
            failures++;
            System.out.println("  FAIL  " + what + "  [" + detail + "]");
        }
    }
}
