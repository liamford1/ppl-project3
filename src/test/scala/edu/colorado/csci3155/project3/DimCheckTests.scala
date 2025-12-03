package edu.colorado.csci3155.project3

import org.scalatest.funsuite.AnyFunSuite

class DimCheckTests extends AnyFunSuite {

    test("Input Test"){
        val inp = MatrixInputs(0, 3, 4)
        val dims = MatrixModelUtilities.checkDimensions(inp)
        assert(dims == (3,4))
    }

    test("Params Test"){
        val param = MatrixParams(1, 5, 6)
        val dims = MatrixModelUtilities.checkDimensions(param)
        assert(dims == (5,6))
    }

    test("Addition Test"){
        val p0 = MatrixParams(0, 2, 3)
        val p1 = MatrixParams(1, 2, 3)
        val e0 = MatrixAdd(p0, p1)
        val dims = MatrixModelUtilities.checkDimensions(e0)
        assert(dims == (2,3))
    }

    test("Addition Error Test"){
        val p0 = MatrixParams(0, 2, 3)
        val p1 = MatrixParams(1, 3, 4)
        val e0 = MatrixAdd(p0, p1)
        try {
            val dims = MatrixModelUtilities.checkDimensions(e0)
            assert(false) // Should not reach here
        } catch {
            case _: DimensionMismatchException => assert(true) // Expected exception
        }
    }

    test("Multiplication Test"){
        val p0 = MatrixParams(0, 2, 13)
        val p1 = MatrixParams(1, 13, 4)
        val e0 = MatrixMul(p0, p1)
        val dims = MatrixModelUtilities.checkDimensions(e0)
        assert(dims == (2,4))
    }

    test("Multiplication Error Test"){
        val p0 = MatrixParams(0, 2, 3)
        val p1 = MatrixParams(1, 4, 5)
        val e0 = MatrixMul(p0, p1)
        try {
            val dims = MatrixModelUtilities.checkDimensions(e0)
            assert(false) // Should not reach here
        } catch {
            case _: DimensionMismatchException => assert(true) // Expected exception
        }
    }



    test("Transpose Test"){
        val p0 = MatrixParams(0, 3, 4)
        val e0 = MatrixTranspose(p0)
        val dims = MatrixModelUtilities.checkDimensions(e0)
        assert(dims == (4,3))
    }

    test("HCat Test"){
        val p0 = MatrixParams(0, 2, 3)
        val p1 = MatrixParams(1, 2, 4)
        val p2 = MatrixParams(2, 2, 1)
        val p3 = MatrixParams(3, 2, 5)
        val e0 = MatrixHCat(Vector(p0, p1, p2, p3))
        val dims = MatrixModelUtilities.checkDimensions(e0)
        assert(dims == (2,13))
    }

    test("HCat Error Test"){
        val p0 = MatrixParams(0, 2, 3)
        val p2 = MatrixParams(2, 3, 3)
        val p1 = MatrixParams(1, 3, 4)
        val e0 = MatrixHCat(Vector(p0, p1, p2))
        try {
            val dims = MatrixModelUtilities.checkDimensions(e0)
            assert(false) // Should not reach here
        } catch {
            case _: DimensionMismatchException => assert(true) // Expected exception
        }
    }

    test("VCat Test"){
        val p0 = MatrixParams(0, 2, 3)
        val p1 = MatrixParams(1, 4, 3)
        val p2 = MatrixParams(2, 1, 3)
        val e0 = MatrixVCat(Vector(p0, p1, p2))
        val dims = MatrixModelUtilities.checkDimensions(e0)
        assert(dims == (7,3))
    }

    test("VCat Error Test"){
        val p0 = MatrixParams(0, 2, 3)
        val p2 = MatrixParams(2, 6, 3)
        val p1 = MatrixParams(1, 3, 4)
        val e0 = MatrixVCat(Vector(p0, p1))
        try {
            val dims = MatrixModelUtilities.checkDimensions(e0)
            assert(false) // Should not reach here
        } catch {
            case _: DimensionMismatchException => assert(true) // Expected exception
        }
    }

    test("Activation Test"){
        val p0 = MatrixParams(0, 5, 7)
        val e0 = MatrixActivation(ActivationFunction.Sigmoid, p0)
        val dims = MatrixModelUtilities.checkDimensions(e0)
        assert(dims == (5,7))
    }

    test("Softmax Test"){
        val p0 = MatrixParams(0, 6, 4)
        val e0 = MatrixSoftmax(p0)
        val dims = MatrixModelUtilities.checkDimensions(e0)
        assert(dims == (6,4))
    }

    test("Dimension check # 1") {
        val p0 = MatrixParams(0, 2, 3)
        val p1 = MatrixInputs(0, 3, 4)
        val p2 = MatrixParams(1, 2, 4)
        val e0 = MatrixMul(p0, p1) // 2x3 * 3x4 = 2x4   
        val e1 = MatrixAdd(e0, p2) // 2x4 + 2x4 = 2x4 
        val e3 = MatrixTranspose(e1) // 4x2
        val e4 = MatrixVCat(Vector(e3, e3)) // 4x2 + 4x2 = 8x2
        val e5 = MatrixHCat(Vector(e4, e4)) // 8x2 + 8x2 = 8x4 
        val e6 = MatrixActivation(ActivationFunction.ReLU, e5)
        val dims = MatrixModelUtilities.checkDimensions(e6)
        assert(dims == (8, 4)) 
    }

    test("Dimension check # 2") {
        val p0 = MatrixParams(0, 4, 2)
        val p1 = MatrixInputs(0, 2, 3)
        val p2 = MatrixParams(1, 4, 3)
        val e0 = MatrixMul(p0, p1) // 4x2 * 2x3 = 4x3   
        val e1 = MatrixAdd(e0, p2) // 4x3 + 4x3 = 4x3 
        val e3 = MatrixTranspose(e1) // 3x4
        val e4 = MatrixVCat(Vector(e3, e3, e3)) // 3x4 + 3x4 + 3x4 = 9x4
        val e5 = MatrixHCat(Vector(e4, e4)) // 9x4 + 9x4 = 9x8 
        val e6 = MatrixSoftmax(e5)
        val dims = MatrixModelUtilities.checkDimensions(e6)
        assert(dims == (9, 8))
    }
    
   

}