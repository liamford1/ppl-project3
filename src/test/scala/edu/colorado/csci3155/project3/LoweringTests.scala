package edu.colorado.csci3155.project3

import org.scalatest.funsuite.AnyFunSuite
import scala.util.Random 
object LoweringTestUtils{

    def lowerAndTest(expr: MatrixExpr, inputDims: Map[Int, (Int, Int)], paramDims: Map[Int, (Int, Int)], eps: Double=10.0): Boolean = {
     /*-- first perform a layout analysis --*/
        val (numInputs, inputLayout, numParams, paramLayout) = MatrixModelUtilities.vectorizeInputsAndParams(expr)  
    /*-- now lower the expression --*/
        val loweredExpr = MatrixModelUtilities.lower(expr, inputLayout, paramLayout)
    /* -- evaluate the original and lowered expressions on random inputs and params -- */ 
        val rand = new Random()

        val inputMats: Map[Int, MatrixOps] = inputDims.map { case (i, (rows, cols)) => 
            val data = Vector.fill(rows)(Vector.fill(cols)(rand.nextDouble() * eps - eps / 2))
            (i -> MatrixOps(data))
        }

        val paramMats: Map[Int, MatrixOps] = paramDims.map { case (i, (rows, cols)) => 
            val data = Vector.fill(rows)(Vector.fill(cols)(rand.nextDouble() * eps - eps / 2))
            (i -> MatrixOps(data))
        }
        
        val invertedInputLayout: Map[Int, (Int, Int, Int)] = inputLayout.map { case (k, v) => (v, k) }
        val invertedParamLayout: Map[Int, (Int, Int, Int)] = paramLayout.map { case (k, v) => (v, k) }
        val inputVec = Vector.tabulate (numInputs)(i => {
            assert (invertedInputLayout.contains(i))
            val (origID, r, c) = invertedInputLayout(i)
            assert (inputMats.contains(origID))
            inputMats(origID)(r,c)
        })
        val paramsVec = Vector.tabulate (numParams)(i => {
            assert (invertedParamLayout.contains(i))
            val (origID, r, c) = invertedParamLayout(i)
            assert (paramMats.contains(origID))
            paramMats(origID)(r,c)
        })

        /*-- evaluate both expressions --*/
        val originalEval = MatrixModelUtilities.evalMatrixModel(expr, inputMats, paramMats)
        val loweredEval =ModelUtilities.evalModel(loweredExpr, VectorOps(inputVec), VectorOps(paramsVec))
        /*-- compare the results --*/
        println("Original Eval: " + originalEval.data)
        println("Lowered Eval: " + loweredEval)
        val flattenedOriginal = originalEval.data.flatten.map{ case x => BigDecimal(x).setScale(4, BigDecimal.RoundingMode.HALF_UP).toDouble }
        val loweredData = loweredEval.map { case x => BigDecimal(x).setScale(4, BigDecimal.RoundingMode.HALF_UP).toDouble }
        /*-- They should each be close to each other --*/
        flattenedOriginal == loweredData
   }
}


class LoweringTests extends AnyFunSuite {
    test("LoweringTest 1 Simple Matrix Add"){
        val expr = MatrixAdd(
            MatrixInputs(0, 2, 2),
            MatrixParams(1, 2, 2)
        )
        val inputDims = Map(0 -> (2,2))
        val paramDims = Map(1 -> (2,2))
        assert (LoweringTestUtils.lowerAndTest (expr, inputDims, paramDims))
    }
    test("Lowering Test 2: Matrix Mul and ReLU"){
        val expr = MatrixActivation(
            ActivationFunction.ReLU,
            MatrixMul(
                MatrixInputs(0, 2, 3),
                MatrixParams(1, 3, 2)
            )
        )
        val inputDims = Map(0 -> (2,3))
        val paramDims = Map(1 -> (3,2))
        assert (LoweringTestUtils.lowerAndTest (expr, inputDims, paramDims))
    }

    test("Lowering Test 3: HCat and VCat"){
        val expr = MatrixHCat(
            Vector(
                MatrixVCat(
                    Vector(
                        MatrixInputs(0, 2, 2),
                        MatrixParams(0, 3, 2)
                    )
                ),
                MatrixParams(1, 5, 5)
            )
        )
        val inputDims = Map(0 -> (2,2))
        val paramDims = Map(0 -> (3,2), 1 -> (5,5))
        assert (LoweringTestUtils.lowerAndTest (expr, inputDims, paramDims))
    }

    test("Lowering Test 4: Softmax"){
        val expr = MatrixSoftmax(
            MatrixMul(MatrixInputs(0, 4, 3), MatrixParams(0, 3, 3))
        )
        val inputDims = Map(0 -> (4,3))
        val paramDims = Map( 0 -> (3,3))
        assert (LoweringTestUtils.lowerAndTest (expr, inputDims, paramDims))
    }



}