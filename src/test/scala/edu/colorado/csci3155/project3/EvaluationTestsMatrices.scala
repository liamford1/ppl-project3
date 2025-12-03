package edu.colorado.csci3155.project3


/* -- Write unit tests for the evaluation of expressions -- */
import org.scalatest.funsuite.AnyFunSuite

class EvaluationTestsMatrices extends AnyFunSuite {

    test("Test evaluation of Matrix Addition") {
        val expr = MatrixAdd(
            MatrixInputs(0, 2, 2),
            MatrixParams(1, 2, 2)
        )
        val inputs = Map(0 -> MatrixOps(Vector(
            Vector(1.0, 2.0),
            Vector(3.0, 4.0)
        )))
        val params = Map(1 -> MatrixOps(Vector(
            Vector(5.0, 6.0),
            Vector(7.0, -8.0)
        )))
        val result = MatrixModelUtilities.evalMatrixModel(expr, inputs, params)
        val expected = MatrixOps(Vector(
            Vector(6.0, 8.0),
            Vector(10.0, -4.0)
        ))
        assert(result.data == expected.data)
    }

    test("Evaluation of Matrix Multiplication") {
        val expr = MatrixMul(
            MatrixInputs(0, 2, 3), /*-- 2*3 matrix --*/
            MatrixParams(1, 3, 2) /*-- 3*2 matrix --*/
        )
        val inputs = Map(0 -> MatrixOps(Vector(
            Vector(1.0, 2.0, 3.0),
            Vector(4.0, 5.0, 6.0)
        )))
        val params = Map(1 -> MatrixOps(Vector(
            Vector(7.0, 8.0),
            Vector(9.0, 10.0),
            Vector(11.0, 12.0)
        )))
        val result = MatrixModelUtilities.evalMatrixModel(expr, inputs, params)
        val expected = MatrixOps(Vector(
            Vector(58.0, 64.0),
            Vector(139.0, 154.0)
        ))
        assert(result.data == expected.data)
    }

    test("Evaluation of Matrix Relu function") {
        val expr = MatrixActivation(
            ActivationFunction.ReLU,
            MatrixInputs(0, 2, 2)
        )
        val inputs = Map(0 -> MatrixOps(Vector(
            Vector(-1.0, 2.0),
            Vector(3.0, -4.0)
        )))
        val result = MatrixModelUtilities.evalMatrixModel(expr, inputs, Map())
        val expected = MatrixOps(Vector(
            Vector(0.0, 2.0),
            Vector(3.0, 0.0)
        ))
        assert(result.data == expected.data)
    }

    test("Evaluation of Matrix Softmax function") {
        val expr = MatrixSoftmax(
            MatrixInputs(0, 2, 2)
        )
        val inputs = Map(0 -> MatrixOps(Vector(
            Vector(1.0, 2.0),
            Vector(3.0, 4.0)
        )))
        val result = MatrixModelUtilities.evalMatrixModel(expr, inputs, Map())
        val expected = MatrixOps(Vector(
            Vector(Math.exp(1) / (Math.exp(1) + Math.exp(2)),
                   Math.exp(2) / (Math.exp(1) + Math.exp(2))),
            Vector(Math.exp(3) / (Math.exp(3) + Math.exp(4)),
                   Math.exp(4) / (Math.exp(3) + Math.exp(4)))
        ))
        assert(result.data.map(row => row.map(x => BigDecimal(x).setScale(4, BigDecimal.RoundingMode.HALF_UP).toDouble)) ==
               expected.data.map(row => row.map(x => BigDecimal(x).setScale(4, BigDecimal.RoundingMode.HALF_UP).toDouble)))
    }

    test("Evaluation of Matrix VCat") {
        val expr = MatrixVCat(Vector(
            MatrixInputs(0, 1, 2),
            MatrixParams(1, 2, 2)
        ))
        val inputs = Map(0 -> MatrixOps(Vector(
            Vector(1.0, 2.0)
        )))
        val params = Map(1 -> MatrixOps(Vector(
            Vector(3.0, 4.0),
            Vector(5.0, 6.0)
        )))
        val result = MatrixModelUtilities.evalMatrixModel(expr, inputs, params)
        val expected = MatrixOps(Vector(
            Vector(1.0, 2.0),
            Vector(3.0, 4.0),
            Vector(5.0, 6.0)
        ))
        assert(result.data == expected.data)
    }

    test("Evaluation of Matrix HCat") {
        val expr = MatrixHCat(Vector(
            MatrixInputs(0, 2, 4),
            MatrixParams(1, 2, 2)
        ))
        val inputs = Map(0 -> MatrixOps(Vector(
            Vector(1.0, 0.5, 1.1, 2.2),
            Vector(2.0, -1.5, 1.1, 3.2)
        )))
        val params = Map(1 -> MatrixOps(Vector(
            Vector(3.0, 4.0),
            Vector(5.0, 6.0)
        )))
        val result = MatrixModelUtilities.evalMatrixModel(expr, inputs, params)
        val expected = MatrixOps(Vector(
            Vector(1.0, 0.5, 1.1, 2.2, 3.0, 4.0),
            Vector(2.0, -1.5, 1.1, 3.2, 5.0, 6.0)
        ))
        assert(result.data == expected.data)
    }

    test("Evaluation of Matrix Transpose") {
        val expr = MatrixTranspose(
            MatrixInputs(0, 2, 3)
        )
        val inputs = Map(0 -> MatrixOps(Vector(
            Vector(1.0, 2.0, 3.0),
            Vector(4.0, 5.0, 6.0)
        )))
        val result = MatrixModelUtilities.evalMatrixModel(expr, inputs, Map())
        val expected = MatrixOps(Vector(
            Vector(1.0, 4.0),
            Vector(2.0, 5.0),
            Vector(3.0, 6.0)
        ))
        assert(result.data == expected.data)
    }

}   