package edu.colorado.csci3155.project3

/*-- Create a higher level of matrix expressions on top of the basic Expr defined in Expressions.scala--*/

/* -- Matrix and vector expressions -- */
trait MatrixExpr extends Expr 
case class MatrixParams(id: Int, rows: Int, cols: Int) extends MatrixExpr /* A parameter matrix with a given id and dimensions */
case class MatrixInputs(id: Int, rows: Int, cols: Int) extends MatrixExpr /* An input matrix with a given id and dimensions */
case class MatrixTranspose(matrix: MatrixExpr) extends MatrixExpr /* Transpose of a matrix resulting in a matrix */
case class MatrixMul(matrix1: MatrixExpr, matrix2: MatrixExpr) extends MatrixExpr /* Matrix-vector multiplication resulting in a vector */
case class MatrixAdd(left: MatrixExpr, right: MatrixExpr) extends MatrixExpr /* Addition of two matrices resulting in a matrix */
case class MatrixActivation(f: ActivationFunction, matrix: MatrixExpr) extends MatrixExpr /* Element-wise activation function on a matrix resulting in a matrix */
case class MatrixSoftmax(matrix: MatrixExpr) extends MatrixExpr /* Softmax applied to each row of the matrix resulting in a matrix */
case class MatrixVCat(matrices: Vector[MatrixExpr]) extends MatrixExpr /* Vertical concatenation of matrices resulting in a matrix */
case class MatrixHCat(matrices: Vector[MatrixExpr]) extends MatrixExpr /* Horizontal concatenation of matrices resulting in a matrix */


type MatrixLayoutMap = Map[(Int, Int, Int), Int] // Map from (id, rows, cols) to index in flattened vector
case class DimensionMismatchException(message: String) extends Exception(message)

class ExprArray2D(val data: Vector[Vector[Expr]]) { /* For use in lowering, we need a 2D array of expressions */

    assert (data.nonEmpty && data.forall(_.length == data.head.length), "All rows must have the same length")
    
    def dims: (Int, Int) = (data.length, data.head.length) // (number of rows, number of columns)

    def apply(row: Int, col: Int): Expr = data(row)(col) // access element at (row, col)

    def getRow(row: Int): Vector[Expr] = data(row) // access entire row

    def getCol(col: Int): Vector[Expr] = data.map(row => row(col)).toVector // access entire column -- more expensive than accessing rows.

    def mapRows (f: Vector[Expr] => Expr): Vector[Expr] = { // apply a transformation to each row.
        data.map(row => f(row))
    }

}

object ExprArray2D {
    /* -- Useful constructor to create a 2D array of expressions -- */
    def tabulate(rows: Int, cols: Int, f: (Int, Int) => Expr): ExprArray2D = {
        val data = Vector.tabulate(rows, cols)(f)
        new ExprArray2D(data)
    }
}

object MatrixModelUtilities {


    def checkDimensions(mdl: MatrixExpr) : (Int, Int) = {
        /*
        * TODO: Compute the dimensions (rows, cols) of the matrix expression 'mdl' and along the way check that the 
        * dimensions are consistent for all operations. If there is a dimension mismatch, throw a DimensionMismatchException with an 
        * appropriate error message.
        * 
        * Note: You will need to implement helper functions to compute
        * dimensions recursively.
        */
        mdl match {
            case MatrixInputs(_, rows, cols) => (rows, cols)
            case MatrixParams(_, rows, cols) => (rows, cols)
            case MatrixTranspose(matrix) => {
                //TODO: Get the dimensions of the inner matrix and transpose them
                val (r, c) = checkDimensions(matrix)
                (c, r)
            }
            case MatrixAdd(left, right) => {
                //TODO: Get the dimensions of both matrices and check that they are the same, then return the dimensions
                val dim_left = checkDimensions(left)
                val dim_right = checkDimensions(right)

                if (dim_left == dim_right) {
                    dim_left
                } else {
                    throw DimensionMismatchException("dims don't match for MatrixAdd")
                }
            }

            case MatrixMul(matrix1, matrix2) => {
                //TODO: Get the dimensions of both matrices and check that they align for multiplication, then return the resulting dimensions
                val (r1, c1) = checkDimensions(matrix1)
                val (r2, c2) = checkDimensions(matrix2)

                if (c1 == r2) {
                    (r1, c2)
                } else {
                    throw DimensionMismatchException("dims don't match for MatrixMul")
                }
            }
            case MatrixActivation(_, matrix) => { checkDimensions(matrix) } // Activation does not change dimensions -- get the inner dimensions and return them
            case MatrixSoftmax(matrix) => { checkDimensions(matrix) } // Softmax does not change dimensions -- get the inner dimensions and return them
            case MatrixVCat(matrices) => { // Vertically concatenate matrices
                //TODO: Get the dimensions of each matrix, check that the number of columns are the same, and sum the number of rows
                val v = matrices.map(m => checkDimensions(m))
                val cols = v.map(_._2)
                val check = cols.forall(_ == cols.head)
                val rows = v.map(_._1)
                val total = rows.sum

                if (check) {
                    (total, cols.head)
                } else {
                    throw DimensionMismatchException("dims don't match for MatrixVCat")
                }
            }
            case MatrixHCat(matrices) => {
                //TODO: Get the dimensions of each matrix, check that the number of rows are the same, and sum the number of columns
                val v = matrices.map(m => checkDimensions(m))
                val rows = v.map(_._1)
                val check = rows.forall(_ == rows.head)
                val cols = v.map(_._2)
                val total = cols.sum

                if (check) {
                    (rows.head, total)
                } else {
                    throw DimensionMismatchException("dims don't match for MatrixHCat")
                }
            }
        }
    }

    def evalMatrixModel(mdl: MatrixExpr, inputs: Map[Int, MatrixOps], params: Map[Int, MatrixOps]): MatrixOps = {
        /*
        * TODO: Evaluate the matrix model 'mdl' given the input matrices 'inputs' and the
        * parameter matrices 'params'. The input map 'inputs' maps MatrixInputs(i, _, _)
        * to inputs(i). The parameter map 'params' maps MatrixParams(i, _, _) to
        * params(i).
        *
        * The result of evaluating the model is a matrix.
        *
        * Note: You will need to implement helper functions to evaluate
        * expressions recursively.
        */
        mdl match {
            case MatrixInputs(id, _, _) => inputs(id)
            case MatrixParams(id, _, _) => params(id)
            case MatrixTranspose(matrix) => {
                // TODO: Evaluate of the inner matrix and transpose 
                // There is a convenient function 'transpose' defined in LinearAlgebra.scala
                val eval = evalMatrixModel(matrix, inputs, params)
                eval.transpose()
            }
            case MatrixAdd(left, right) => {
                // TODO: Evaluate both matrices and add them
                // There is a convenient function '+' defined in LinearAlgebra.scala
                val eval_left = evalMatrixModel(left, inputs, params)
                val eval_right = evalMatrixModel(right, inputs, params)
                eval_left + eval_right
            }

            case MatrixMul(matrix1, matrix2) => {
                //TODO: Evaluate both matrices and multiply them 
                // There is a convenient function '*' defined in LinearAlgebra.scala
                val eval1 = evalMatrixModel(matrix1, inputs, params)
                val eval2 = evalMatrixModel(matrix2, inputs, params)
                eval1 * eval2
            }
            case MatrixActivation(f, matrix) => {
                // TODO: Evaluate the inner matrix and apply the activation function element-wise
                // There is a convenient function 'map' defined in LinearAlgebra.scala to apply a function element-wise
                // Note the activation functions are defined in Expressions.scala
                // RELU: Math.max(0.0D, x)
                // Sigmoid: 1 / (1 + Math.exp(-x))
                // Tanh: Math.tanh(x)
                val eval = evalMatrixModel(matrix, inputs, params)
                f match {
                    case ActivationFunction.ReLU => eval.map(x => Math.max(0.0D, x))
                    case ActivationFunction.Sigmoid => eval.map(x => 1 / (1 + Math.exp(-x)))
                    case ActivationFunction.Tanh => eval.map(x => Math.tanh(x))
                }
            }

            case MatrixSoftmax(matrix) => {
                //TODO: Evaluate the inner matrix and apply softmax to each row
                // There is a convenient function 'softmaxRows' defined in LinearAlgebra.scala
                val eval = evalMatrixModel(matrix, inputs, params)
                eval.softmaxRows
            }
             
            case MatrixVCat(matrices) => {
                // TODO: Evaluate each matrix using map and vertically concatenate the results
                // To vertically concatenate two matrices A and B, you can use the `flatten` function to take a vector of vectors and make it into a single vector.
                val eval = matrices.map(m => evalMatrixModel(m, inputs, params))
                val all_data = eval.map(_.data).flatten
                MatrixOps(all_data)
            }

            case MatrixHCat(matrices) => {
                // TODO: Evaluate each matrix using map and horizontally concatenate the results
                // To do the horizontal concatenation, you will need to access each row of the matrices and concatenate the rows together.
                // Writing helper functions may be very useful here.
                val eval = matrices.map(m => evalMatrixModel(m, inputs, params))
                val rows = eval.head.data.length
                val concat = Vector.tabulate(rows) {
                    i => eval.flatMap(matrix => matrix.data(i))
                }
                MatrixOps(concat)
            }
        }
    }

    /* -- 
    * Lowering related function to vectorize the inputs and parameters
    * function: vectorizeInputsAndParams
    *   - Inputs: MatrixExpr
    *  - Outputs: (numInputs: Int, inputLayout: MatrixLayoutMap, numParams: Int, paramLayout: MatrixLayoutMap)
    *  - Description: This function takes a matrix expression and computes the total number of scalar inputs and parameters
    *     required to represent all MatrixInputs and MatrixParams in the expression.
    *     The layout map takes a tuple (id, row, col) and maps it to the corresponding index in the flattened vector.
    * 
    * Students need not implement anything in this function and the details can be skipped if desired.
    * --*/
    def vectorizeInputsAndParams(mdl: MatrixExpr): (Int, MatrixLayoutMap, Int, MatrixLayoutMap) = {
        /* -- helper function to layout a single matrix -- */
        def layoutMatrix(map: MatrixLayoutMap, numParams: Int, id: Int, rows: Int, cols: Int) : (MatrixLayoutMap, Int) = {
            val mappings = {
                for (r <- 0 until rows;
                    c <- 0 until cols)
                    yield ((id, r, c) -> (numParams + r * cols + c) ) // yield a sequences of tuples that map (id, r, c) to the flattened index
            }
            val updatedMap = map ++ mappings.toMap // add the new mappings to the existing map
            (updatedMap, numParams + rows * cols) // return the updated map and the new number of parameters
        }
        
        def layoutAllParams(mdl: MatrixExpr, map: MatrixLayoutMap, numParams: Int) : (MatrixLayoutMap, Int) = mdl match {
            case MatrixParams(id, rows, cols) => {
                layoutMatrix(map, numParams, id, rows, cols) // layout this parameter matrix
            }
            case MatrixInputs(_, _, _) => (map, numParams) // do nothing for input matrices
            case MatrixTranspose(matrix) => layoutAllParams(matrix, map, numParams) // recurse into the transposed matrix
            case MatrixAdd(left, right) => {
                val (mapAfterLeft, numParamsAfterLeft) = layoutAllParams(left, map, numParams) // recurse into the left matrix
                layoutAllParams(right, mapAfterLeft, numParamsAfterLeft) // recurse into the right matrix
            }
            case MatrixMul(matrix1, matrix2) => {
                val (mapAfterMat1, numParamsAfterMat1) = layoutAllParams(matrix1, map, numParams)// recurse into the first matrix
                layoutAllParams(matrix2, mapAfterMat1, numParamsAfterMat1)// recurse into the second matrix
            }
            case MatrixActivation(_, matrix) => layoutAllParams(matrix, map, numParams) // recurse into the matrix
            case MatrixSoftmax(matrix) => layoutAllParams(matrix, map, numParams) // recurse into the matrix
            case MatrixVCat(matrices) => {
                matrices.foldLeft((map, numParams)) { case ((currentMap, currentNum), mat) =>
                    layoutAllParams(mat, currentMap, currentNum)    } // recurse into each matrix and accumulate the results
            }
            case MatrixHCat(matrices) => {
                matrices.foldLeft((map, numParams)) { case ((currentMap, currentNum), mat) =>
                    layoutAllParams(mat, currentMap, currentNum)    } // recurse into each matrix and accumulate the results
            }   
        }
        //-- helper function to layout all input matrices -- //
        // Identical to layoutAllParams but for MatrixInputs
        //TODO: Refactor to avoid code duplication
        def layoutAllInputs(mdl: MatrixExpr, map: MatrixLayoutMap, numInputs: Int) : (MatrixLayoutMap, Int) = mdl match {
            case MatrixInputs(id, rows, cols) => {
                layoutMatrix(map, numInputs, id, rows, cols)
            }
            case MatrixParams(_, _, _) => (map, numInputs)
            case MatrixTranspose(matrix) => layoutAllInputs(matrix, map, numInputs)
            case MatrixAdd(left, right) => {
                val (mapAfterLeft, numInputsAfterLeft) = layoutAllInputs(left, map, numInputs)
                layoutAllInputs(right, mapAfterLeft, numInputsAfterLeft)
            }
            case MatrixMul(matrix1, matrix2) => {
                val (mapAfterMat1, numInputsAfterMat1) = layoutAllInputs(matrix1, map, numInputs)
                layoutAllInputs(matrix2, mapAfterMat1, numInputsAfterMat1)
            }
            case MatrixActivation(_, matrix) => layoutAllInputs(matrix, map, numInputs)
            case MatrixSoftmax(matrix) => layoutAllInputs(matrix, map, numInputs)
            case MatrixVCat(matrices) => {
                matrices.foldLeft((map, numInputs)) { case ((currentMap, currentNum), mat) =>
                    layoutAllInputs(mat, currentMap, currentNum)    }
            }
            case MatrixHCat(matrices) => {
                matrices.foldLeft((map, numInputs)) { case ((currentMap, currentNum), mat) =>
                    layoutAllInputs(mat, currentMap, currentNum)    }
            }   
        }
        //-- compute both layouts --//
        val (paramLayout, numParams) = layoutAllParams(mdl, Map(), 0)
        val (inputLayout, numInputs) = layoutAllInputs(mdl, Map(), 0)
        (numInputs, inputLayout, numParams, paramLayout) // return the results
    }

    def lowerToScalars(mdl: MatrixExpr, inputLayout: MatrixLayoutMap, paramLayout: MatrixLayoutMap): ExprArray2D = {
        /*
        * TODO: Lower the matrix expression 'mdl' to an expression over scalars.
        *
        * The inputLayout and paramLayout maps provide the mapping from
        * MatrixInputs and MatrixParams to their corresponding indices
        * in the flattened input and parameter vectors.
        *
        * The result of lowering is an expression over scalars.
        *
        * Note: You will need to implement helper functions to lower
        * expressions recursively.
        */
        mdl match {
            case MatrixParams(id, rows, cols) => { /* Lower parameter matrix to scalar parameters */
                ExprArray2D.tabulate(rows, cols, (r, c) => ScalarParam(paramLayout((id, r, c)))) /*-- the function ExprArray2D.tabulate creates a 2D array of expressions --*/
            }

            case MatrixInputs(id, rows, cols) => { /* Lower input matrix to scalar inputs */
                ExprArray2D.tabulate(rows, cols, (r, c) => ScalarInput(inputLayout((id, r, c))))
            }

            case MatrixTranspose(matrix) => {
                //TODO: lower the `matrix` and transpose the resulting 2D array of expressions
                // There is a convenient function 'getCol` defined in ExprArray2D to access column or alternatively, you can access the entries of
                // directly using apply(row, col)
                val lowered = lowerToScalars(matrix, inputLayout, paramLayout)
                val rows = lowered.dims._1
                val cols = lowered.dims._2
            
                ExprArray2D.tabulate(cols, rows, (r, c) => {
                    lowered(c, r)
                })
            }

            case MatrixAdd(left, right) => {
                //TODO: lower both matrices and add the resulting 2D arrays of expressions
                val lowered1 = lowerToScalars(left, inputLayout, paramLayout)
                val lowered2 = lowerToScalars(right, inputLayout, paramLayout)
                if (lowered1.dims._1 != lowered2.dims._1 || lowered1.dims._2 != lowered2.dims._2) {
                    throw DimensionMismatchException("dims don't match for matrix add")
                }

                ExprArray2D.tabulate(lowered1.dims._1, lowered1.dims._2, (r, c) => {
                    ScalarAdd(Vector(lowered1(r, c), lowered2(r, c)))
                })
            } 

            case MatrixMul(matrix1, matrix2) => {
                // TODO: lower both matrices and multiply the resulting 2D array of expressions (matrix1) with the 2D array of expressions (matrix2)

                //BEGIN SOLUTION
                val loweredMat1 = lowerToScalars(matrix1, inputLayout, paramLayout)
                val loweredMat2 = lowerToScalars(matrix2, inputLayout, paramLayout)
                if (loweredMat1.dims._2 != loweredMat2.dims._1) {
                    throw new DimensionMismatchException("Matrix dimensions do not align for multiplication")
                }
                ExprArray2D.tabulate(loweredMat1.dims._1, loweredMat2.dims._2, (r, c) => {
                    // Make an expression for the (r,c) entry of the product
                    val products = for (k <- 0 until loweredMat1.dims._2) yield 
                        ScalarMul(Vector(loweredMat1(r, k), loweredMat2(k, c)))
                    ScalarAdd(products.toVector)
                })
                //END SOLUTION
            }

            case MatrixActivation(f, matrix) => {
                //TODO: lower the `matrix` and apply the activation function element-wise to the resulting 2D array of expressions
                val lowered = lowerToScalars(matrix, inputLayout, paramLayout)

                ExprArray2D.tabulate(lowered.dims._1, lowered.dims._2, (r, c) => {
                    Activation(f, Vector(lowered(r, c)))
                })
            }

            case MatrixSoftmax(matrix) => {
                val loweredMat = lowerToScalars(matrix, inputLayout, paramLayout)
                val softmax_rows = loweredMat.mapRows(Softmax(_))
                // Note: Softmax lowering translates to a single expression that is a vector. 
                // This is a minor issue that we may need to fix. For now, it works out since we only use softmax at the very end of the model.
                ExprArray2D(Vector(softmax_rows))
            }

            case MatrixVCat(matrices) => {
                //TODO: lower each matrix and vertically concatenate the resulting 2D arrays of expressions
                // It helps to have implemented the eval function to understand how vertical concatenation works.
                val lowered = matrices.map(m => lowerToScalars(m, inputLayout, paramLayout))
                val rows = lowered.map(m => m.data).flatten
                ExprArray2D(rows)
            }

            case MatrixHCat(matrices) => {
                //BEGIN SOLUTION
                val loweredMats = matrices.map(m => lowerToScalars(m, inputLayout, paramLayout)) // lower each matrix
                val nrows = loweredMats.head.dims._1 // number of rows of the first matrix
                loweredMats.foreach(m => if (m.dims._1 != nrows) { // check that all matrices have the same number of rows
                    throw new DimensionMismatchException("All matrices must have the same number of rows for horizontal concatenation")
                })
                /*-- concatenate the corresponding rows of all the lowered matrices --*/
                val concatenatedData = (0 until nrows).map { rowIndex => // for each row index
                    loweredMats.flatMap(m => m.data(rowIndex)) // concatenate the corresponding rows
                }.toVector // convert to vector
                ExprArray2D(concatenatedData)
                //END SOLUTION
            }

        }
    }



    def lower(mdl: MatrixExpr, inputLayout: MatrixLayoutMap, paramLayout: MatrixLayoutMap ): Expr = {
        /*
        * Lower the matrix expression 'mdl' to an expression over scalars.
        *
        * The result of lowering is an expression over scalars along with
        * the input and parameter layout maps.
        *
        * Note: You will need to implement helper functions to lower
        * expressions recursively.
        */
        val loweredArray = lowerToScalars(mdl, inputLayout, paramLayout)
        val flattenedExprs = loweredArray.data.flatten
        if (flattenedExprs.length == 1) {
            flattenedExprs.head // Just return the single expression
        } else {
            VCat(flattenedExprs) // Combine all expressions into a vector
        }
    }

            

}