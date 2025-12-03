package edu.colorado.csci3155.project3

import scala.util.Random

type ModelInputs = Map[Int, MatrixOps]

class Optimizer(mdl: MatrixExpr, seed: Int = 12345 ){
    val rng = new Random(seed)
    val learningRate: Double = 0.01
    val (numInputs, inputLayout, numParams, paramLayout) = MatrixModelUtilities.vectorizeInputsAndParams(mdl)
    val inverseInputLayout: Map[Int, (Int, Int, Int)] = inputLayout.map { case (k, v) => (v, k) }
    val inverseParamLayout: Map[Int, (Int, Int, Int)] = paramLayout.map { case (k, v) => (v, k) }
    val loweredModel: Expr = MatrixModelUtilities.lower(mdl, inputLayout, paramLayout)
    //println(loweredModel)
    val sd = 2.0 
    val beta1 = 0.9
    val beta2 = 0.999
    val eps = 1e-8
    var params: VectorOps = VectorOps(Vector.fill(numParams)(rng.nextGaussian() * sd))
    var firstMoment: VectorOps = VectorOps(Vector.fill(numParams)(0.0))
    var secondMoment: VectorOps = VectorOps(Vector.fill(numParams)(0.0))

    def computeLoss(batchInputs: Vector[ModelInputs], batchOutput: Vector[Vector[Double]]): Double = {
        /*
        * Compute the total loss over the given batch of inputs and expected outputs.
        * 
        * We will assume squared error loss function: L = sum_i (y_i - t_i)^2
        *
        * The inputs are given as a list of input maps, where each map
        * maps input IDs to their corresponding MatrixOps values.
        *
        * The expected outputs are given as a list of vectors, where each
        * vector corresponds to the expected output for the respective
        * input map in 'batchInputs'.
        */
        val batchSize = batchInputs.length
        val totalLoss = batchInputs.zip(batchOutput).map { 
            case (inputMap: ModelInputs, expectedOutput: Vector[Double]) => {
                /* constitute the input map */
                /*
                val inputVec = Vector.tabulate(numInputs)(j => {
                    assert (inverseInputLayout.contains(j))
                    val (origID, r, c) = inverseInputLayout(j)
                    assert (inputMap.contains(origID))
                    inputMap(origID)(r,c)
                })*/
                // TODO: Fix this code below to handle inputs properly later 
                val inputVec = inputMap(0).data.flatten
                val outputValues: Vector[Double] = ModelUtilities.evalModel(loweredModel, VectorOps(inputVec), params)
                assert (outputValues.length == expectedOutput.length)
                /*-- The overall output is a vector --*/ 
                val loss = outputValues.zip(expectedOutput).map { case (predictedValue: Double, expectedValue:Double) => 
                    //println(s"Predicted: $predictedValue, Expected: $expectedValue")
                    val error = predictedValue - expectedValue
                    error * error
                }.sum
                loss
            }
         }.sum
         
         totalLoss / batchSize
    }   
    var t: Int = 1
    def step(batchInputs: Vector[ModelInputs], batchOutput: Vector[Vector[Double]]) = { 
        /*
        * Perform one step of optimization on the model using the given
        * batch of inputs and expected outputs.
        * 
        * We will assume squared error loss function: L = sum_i (y_i - t_i)^2
        *
        * The inputs are given as a list of input maps, where each map
        * maps input IDs to their corresponding MatrixOps values.
        *
        * The expected outputs are given as a list of vectors, where each
        * vector corresponds to the expected output for the respective
        * input map in 'batchInputs'.
        *
        * This function should update the model parameters in place
        * using gradient descent.
        */
    
        val batchSize = batchInputs.length
        val paramGradients = VectorOps(Vector.fill(numParams)(0.0))
        
        val batchGradients: Vector[VectorOps] = {
             batchInputs.zip(batchOutput).map { 
                case (inputMap: ModelInputs, expectedOutput: Vector[Double]) => {
                    /* constitute the input map */
                   /* val inputVec = Vector.tabulate(numInputs)(j => {
                        assert (inverseInputLayout.contains(j))
                        val (origID, r, c) = inverseInputLayout(j)
                        assert (inputMap.contains(origID))
                        inputMap(origID)(r,c)
                    })*/
                    val inputVec = inputMap(0).data.flatten // This will not work in general. Need to fix later.
                    val (outputValues: Vector[Double], outputJacobians: Vector[VectorOps]) = ModelUtilities.evalWithJacobian(loweredModel, VectorOps(inputVec), params)
                    assert (outputValues.length == expectedOutput.length)
                    /*-- The overall output is a vector --*/ 
                    val bGrad: VectorOps = {
                        (outputValues.zip(expectedOutput).zip(outputJacobians)).foldLeft (paramGradients) {
                            case (grad: VectorOps, ((predictedValue: Double, expectedValue:Double), outputGrad: VectorOps)) => {
                                val error = predictedValue - expectedValue
                                val g = outputGrad.scalarMultiply(2 * error / batchSize)
                                grad + g
                            }
                        }
                    }
                    bGrad
                }
             }
        }.toVector
        val totGrad = batchGradients.reduce( (g1, g2) => g1 + g2 )
        /*-- Update parameters --*/
        firstMoment = firstMoment.scalarMultiply(beta1) + totGrad.scalarMultiply(1 - beta1)
        val gradSquared = totGrad.map(x => x * x)
        secondMoment = secondMoment.scalarMultiply(beta2) + gradSquared.scalarMultiply(1 - beta2)
        t = t + 1 // update time 
        val correctedFirstMoment = if (t <= 100) { firstMoment.scalarMultiply(1.0 / (1 - Math.pow(beta1, t))) } else { firstMoment }
        val correctedSecondMoment = if (t <= 100) {secondMoment.scalarMultiply(1.0 / (1 - Math.pow(beta2, t)))} else { secondMoment }
        val adjustedGradient = VectorOps( Vector.tabulate (numParams)( i => {
            correctedFirstMoment(i) / (Math.sqrt(correctedSecondMoment(i)) + eps)
        }) )
        params = params + adjustedGradient.scalarMultiply(-learningRate)

    }

    

}