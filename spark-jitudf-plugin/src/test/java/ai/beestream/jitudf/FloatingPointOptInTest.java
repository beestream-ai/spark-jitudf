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
package ai.beestream.jitudf;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import org.apache.spark.sql.api.java.UDF1;
import org.apache.spark.sql.types.DataType;
import org.apache.spark.sql.types.DataTypes;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

/**
 * RAPIDS lets a GPU result differ from Spark's only behind {@code spark.rapids.sql.incompatibleOps.enabled}.
 * The opt-in is a property of the query's contract, not of the backend that happens to compile it,
 * so both backends must make the same admission decision for every UDF here, with the switch off and on.
 */
class FloatingPointOptInTest {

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

    /** Floating point hidden inside an all-integer signature. */
    public static final class SinInInt implements UDF1<Integer, Integer> {
        private static final long serialVersionUID = 1L;
        @Override
        public Integer call(Integer a) {
            return (int) (Math.sin(a) * 1000.0);
        }
    }

    public static final class IntOnly implements UDF1<Integer, Integer> {
        private static final long serialVersionUID = 1L;
        @Override
        public Integer call(Integer a) {
            return a * a * 31 + 7;
        }
    }

    private static final DataType[] D = { DataTypes.DoubleType };
    private static final DataType[] I = { DataTypes.IntegerType };

    @ParameterizedTest
    @ValueSource(strings = { TornadoUdfProvider.BACKEND_TORNADO_RUNTIME, TornadoUdfProvider.BACKEND_CUDF_TRANSFORM })
    void floatingPointNeedsTheOptIn(String backend) {
        refusedOffAcceptedOn(backend, new Sin(), D, DataTypes.DoubleType, "fp_sin");
        refusedOffAcceptedOn(backend, new Scale(), D, DataTypes.DoubleType, "fp_scale");
        refusedOffAcceptedOn(backend, new SinInInt(), I, DataTypes.IntegerType, "fp_sin_in_int");
    }

    @ParameterizedTest
    @ValueSource(strings = { TornadoUdfProvider.BACKEND_TORNADO_RUNTIME, TornadoUdfProvider.BACKEND_CUDF_TRANSFORM })
    void integerArithmeticNeedsNoOptIn(String backend) {
        for (boolean on : new boolean[] { false, true }) {
            ProviderHarness.Outcome o = ProviderHarness.compile(backend, new IntOnly(), I, DataTypes.IntegerType, false, "int_only_" + on, on);
            assertTrue(o.accepted(), backend + ", incompatibleOps=" + on + ": " + o);
        }
    }

    private static void refusedOffAcceptedOn(String backend, Object udf, DataType[] in, DataType out, String name) {
        ProviderHarness.Outcome off = ProviderHarness.compile(backend, udf, in, out, false, name + "_off", false);
        assertFalse(off.accepted(), backend + ", incompatibleOps=false, " + name + " must stay on the CPU: " + off);
        assertTrue(String.valueOf(off.decision()).contains(SparkSemantics.INCOMPATIBLE_OPS), backend + ": the refusal names the switch: " + off);
        ProviderHarness.Outcome on = ProviderHarness.compile(backend, udf, in, out, false, name + "_on", true);
        assertTrue(on.accepted(), backend + ", incompatibleOps=true, " + name + " is compiled: " + on);
    }
}
