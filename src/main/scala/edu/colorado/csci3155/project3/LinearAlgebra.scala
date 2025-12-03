package edu.colorado.csci3155.project3

/*-- 
  Define vectors, matrices, and basic linear algebra operations
--*/

class VectorOps(val data: Vector[Double]) {

    /*-- Create a vector from a single scalar value --*/
    def this(value: Double) = this(Vector(value))
    /*-- Create a vector of given length filled with the given scalar value --*/
    def this(value: Double, length: Int) = this(Vector.fill(length)(value))
    /*-- Create a vector of given length using a function to generate each element --*/
    def this(value: Double, length: Int, f: Int => Double) = this(Vector.tabulate(length)(f))
    val length: Int = data.length
    /*-- Access element at index k --*/
    def apply(k:Int): Double = data(k)
    /*-- Map a function over all elements of the vector --*/
    def map(f: Double => Double): VectorOps = {
        new VectorOps(data.map(f))
    }
    /*-- compute the softmax of the vector --*/
    def softmax: VectorOps = {
        val maxVal = data.max
        val expData = data.map(x => Math.exp(x - maxVal)) // for numerical stability
        val sumExp = expData.sum
        assert (sumExp >= 1E-10, "Sum of exponentials is too small, possible numerical instability") // should not happen
        assert (sumExp.isFinite, "Sum of exponentials is not finite, possible numerical instability")
        new VectorOps(expData.map(_ / sumExp))
    }
    /*-- Vector addition --*/
    def +(that: VectorOps): VectorOps = {
        require(this.data.length == that.data.length, "Vector sizes must match for addition")
        new VectorOps(this.data.zip(that.data).map { case (x, y) => x + y })
    }
    /*-- Dot product --*/
    def *(that: VectorOps): Double = {
        require(this.data.length == that.data.length, "Vector sizes must match for dot product")
        this.data.zip(that.data).map { case (x, y) => x * y }.sum
    }
    /*-- Scalar multiplication --*/
    def scalarMultiply(scalar: Double): VectorOps = {
        new VectorOps(this.data.map(_ * scalar))
    }
    /*-- Element-wise multiplication --*/
    def :* (that: VectorOps): VectorOps = {
        require(this.data.length == that.data.length, "Vector sizes must match for element-wise multiplication")
        new VectorOps(this.data.zip(that.data).map { case (x, y) => x * y })
    }
}

class MatrixOps(val data: Vector[Vector[Double]]) {
    assert (data.nonEmpty && data.forall(_.length == data.head.length), "All rows must have the same length")
    //def this(inp: Vector[VectorOps]) = this(inp.map(_.data))
    
    val dims = (data.length, data.head.length) // (number of rows, number of columns)
    def +(that: MatrixOps): MatrixOps = {
        require(this.dims == that.dims, "Matrix sizes must match for addition")
        MatrixOps(this.data.zip(that.data).map { case (rowA, rowB) => rowA.zip(rowB).map { case (x, y) => x + y } })
    }

    def apply(rowIndex: Int, colIndex: Int): Double = {
        this.data(rowIndex)(colIndex)
    }

    def apply(rowIndex: Int): Vector[Double] = {
        this.data(rowIndex)
    }

    def column(colIndex: Int): Vector[Double] = {
        this.data.map(row => row(colIndex)).toVector
    }

    def map(f: Double => Double): MatrixOps = {
        MatrixOps(this.data.map(row => row.map(f)))
    }

    def transpose(): MatrixOps = {
        val transposedData = (0 until dims._2).map { colIndex =>
            this.column(colIndex)
        }.toVector
        MatrixOps(transposedData)
    }

    /*- Matrix multiplication --*/
    def *(that: MatrixOps): MatrixOps = {
        require(this.dims._2 == that.dims._1, "Matrix sizes are not compatible for multiplication")
        // Make it time efficient by precomputing transpose  
        val trpThat = that.transpose()

        val resultData = this.data.map { rowA =>
            trpThat.data.map { rowB =>
                rowA.zip(rowB).map { case (x, y) => x * y }.sum //dot product -- can be optimized further
            }
        }
        MatrixOps(resultData.map(_.toVector))
    }

    /*-- Scalar multiplication --*/
    def scalarMultiply(scalar: Double): MatrixOps = {
        new MatrixOps(this.data.map(row => row.map(_ * scalar)))
    }

    /*-- Multiply the matrix with a vector --*/
    def vectorMultiply(vec: VectorOps): VectorOps = {
        require(this.dims._2 == vec.length, "Matrix and vector sizes are not compatible for multiplication")
        VectorOps (
            this.data.map { row =>
                row.zip(vec.data).map { case (x, y) => x * y }.sum
            }.toVector
        )
    }
    /* -- Compute the softmax of each row in the matrix -- */
    def softmaxRows: MatrixOps = {
        val expData = this.data.map { row =>  {
                // WARNING: Copy and pasted from VectorOps.softmax -- keep in sync if changes are made
                // Consider refactoring to avoid code duplication
                val maxVal = row.max
                val expRow = row.map(x => Math.exp(x - maxVal)) // for numerical stability
                val sumExp = expRow.sum
                assert (sumExp >= 1E-10, "Sum of exponentials is too small, possible numerical instability") // should not happen
                assert (sumExp.isFinite, "Sum of exponentials is not finite, possible numerical instability")
                expRow.map(_ / sumExp)
            }
        }
        MatrixOps(expData)
    }
}

object MatrixOps {
    // Creating a diagonal matrix from a vector -- this may no longer be needed.
    def diagonalMatrix(diagonalElements: VectorOps): MatrixOps = {
        val size = diagonalElements.length
        val data = Vector.tabulate(size, size) { (i, j) =>
            if (i == j) diagonalElements(i) else 0.0
        }
        MatrixOps(data)
    }
}