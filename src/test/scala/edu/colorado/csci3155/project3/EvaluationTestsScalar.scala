package edu.colorado.csci3155.project3

/* -- Write unit tests for the evaluation of expressions -- */
import org.scalatest.funsuite.AnyFunSuite

class EvaluationTestsScalar extends AnyFunSuite {

    test("Test evaluation of simple addition") {
        val expr = ScalarAdd(Vector(ScalarConst(2.0), ScalarConst(3.0), ScalarConst(5.0)))
        val result = ModelUtilities.evalModel(expr, new VectorOps(0.0), new VectorOps(0.0))
        assert(result == Vector(10.0))
    }

    test("Test evaluation of multiplication and addition") {
        val expr = ScalarAdd(Vector(ScalarMul(Vector(ScalarConst(2.0), ScalarConst(3.0))), ScalarConst(4.0)))
        val result = ModelUtilities.evalModel(expr, new VectorOps(0.0), new VectorOps(0.0))
        assert(result == Vector(10.0))
    }

    test("Test evaluation of ReLU activation") {
        val expr = Activation(ActivationFunction.ReLU, Vector(ScalarConst(-2.0), ScalarConst(3.0), ScalarConst(-1.0)))
        val result = ModelUtilities.evalModel(expr, new VectorOps(0.0), new VectorOps(0.0))
        assert(result == Vector(0.0, 3.0, 0.0))
    }

    test("Test evaluation of Sigmoid activation") {
        val expr = Activation(ActivationFunction.Sigmoid, Vector(ScalarConst(0.0), ScalarConst(1.0)))
        val result = ModelUtilities.evalModel(expr, new VectorOps(0.0), new VectorOps(0.0))
        assert(result.map(x => BigDecimal(x).setScale(4, BigDecimal.RoundingMode.HALF_UP).toDouble) == 
               Vector(0.5, 0.7311))
    }

    test("Test evaluation of Softmax") {
        val expr = Softmax(Vector(ScalarConst(1.0), ScalarConst(2.0), ScalarConst(3.0)))
        val result = ModelUtilities.evalModel(expr, new VectorOps(0.0), new VectorOps(0.0))
        val expected = Vector(Math.exp(1) / (Math.exp(1) + Math.exp(2) + Math.exp(3)),
                              Math.exp(2) / (Math.exp(1) + Math.exp(2) + Math.exp(3)),
                              Math.exp(3) / (Math.exp(1) + Math.exp(2) + Math.exp(3)))
        assert(result.map(x => BigDecimal(x).setScale(4, BigDecimal.RoundingMode.HALF_UP).toDouble) == 
               expected.map(x => BigDecimal(x).setScale(4, BigDecimal.RoundingMode.HALF_UP).toDouble))
    }
    test("Test evaluation with ScalarInput and ScalarScalarParam") {
        val expr = ScalarAdd(Vector(ScalarInput(0), ScalarParam(1), ScalarConst(3.0)))
        val ScalarInputs = new VectorOps(Vector(2.0))
        val ScalarParams = new VectorOps(Vector(0.0, 4.0))
        val result = ModelUtilities.evalModel(expr, ScalarInputs, ScalarParams)
        assert(result == Vector(9.0))
    }

    test("Test evaluation of Tanh activation") {
        val expr = Activation(ActivationFunction.Tanh, Vector(ScalarConst(0.0), ScalarConst(1.0), ScalarConst(-1.0)))
        val result = ModelUtilities.evalModel(expr, new VectorOps(0.0), new VectorOps(0.0))
        val expected = Vector(Math.tanh(0.0), Math.tanh(1.0), Math.tanh(-1.0))
        assert(result.map(x => BigDecimal(x).setScale(4, BigDecimal.RoundingMode.HALF_UP).toDouble) == 
               expected.map(x => BigDecimal(x).setScale(4, BigDecimal.RoundingMode.HALF_UP).toDouble))

    }

    test("Test evaluation of nested expressions") {
        val expr = Activation(ActivationFunction.ReLU, 
                              Vector(ScalarAdd(Vector(ScalarConst(-1.0), ScalarConst(2.0))), 
                                     ScalarMul(Vector(ScalarConst(3.0), ScalarConst(-4.0)))))
        val result = ModelUtilities.evalModel(expr, new VectorOps(0.0), new VectorOps(0.0))
        assert(result == Vector(1.0, 0.0))
    }

    test("Test VCat evaluation") {
        val expr = VCat(Vector(ScalarConst(1.0), ScalarConst(2.0), ScalarConst(3.0)))
        val result = ModelUtilities.evalModel(expr, new VectorOps(0.0), new VectorOps(0.0))
        assert(result == Vector(1.0, 2.0, 3.0))
    }


}