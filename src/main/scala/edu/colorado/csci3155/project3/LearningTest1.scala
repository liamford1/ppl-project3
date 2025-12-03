package edu.colorado.csci3155.project3

/*-- 
Create a complicated function to test the learning algorithm
 -- This is just for fun and to see how well the learning algorithm can approximate
 
--*/

@main def LearningTest1(): Unit = {
    def functionToLearn(input: MatrixOps): Vector[Double] = {
        val x = input(0,0)
        val y = input(1,0)
        Vector(
            Math.sin(Math.PI * x/4) + 2* Math.cos(Math.PI * y/10) + x - y * Math.cos(Math.PI * x/4) 
           - 0.5 * Math.sin(Math.PI * y/10)
            )
    }
    val inputSize = 2
    val outputSize = 1
    val batchSize = 8

    val inputRange = (-2.0, 2.0)

    val network: MatrixExpr = {
        val inputs = MatrixInputs(0, 2, 1) 
        /* -- make a two layer neural network -- */ 
        val W1 = MatrixParams(0, 10, 2) // weights for layer 1
        val b1 = MatrixParams(1, 10, 1) // bias for layer 1
        val W2 = MatrixParams(2, 5, 10) // weights for layer 2
        val b2 = MatrixParams(3, 5, 1) // bias for layer 2
        val W3 = MatrixParams(4, 1, 5) // weights for layer 3
        val b3 = MatrixParams(5, 1, 1) // bias for layer 3
        val l1_pre = MatrixAdd(MatrixMul(W1, inputs), b1)
        val l1 = MatrixActivation(ActivationFunction.ReLU, l1_pre)
        val l2_pre = MatrixAdd(MatrixMul(W2, l1), b2)
        val l2 = MatrixActivation(ActivationFunction.Tanh, l2_pre)
        MatrixAdd(MatrixMul(W3, l2), b3)
    }

    val (nInputs, inputLayout, nParams, paramLayout) = 
        MatrixModelUtilities.vectorizeInputsAndParams(network)

    val optimizer = new Optimizer(network, seed=42)
    val numEpochs = 10000

    def make_batch(batchSize: Int, inputSize: Int): (Vector[ModelInputs], Vector[Vector[Double]]) = {
        val inputs: Vector[ModelInputs] = Vector.fill(batchSize)(
            Map ( 0 -> MatrixOps(Vector.fill(inputSize,1)( (inputRange._2 - inputRange._1) * scala.util.Random.nextDouble() + inputRange._1 )))
            )
        val targets = inputs.map{ case inp: ModelInputs => functionToLearn(inp(0)) }
        (inputs, targets)
    }

    for (epoch <- 1 to numEpochs) {
        val (batchInputs, batchTargets) = make_batch(batchSize, inputSize)
        optimizer.step(batchInputs, batchTargets)
        if (epoch % 500 == 0) {
            val loss = optimizer.computeLoss(batchInputs, batchTargets)
            println(s"Epoch $epoch, Loss: $loss")
        }
    }

    /*-- Now plot the results --*/
    val plotPoints = 50
    val xValues = Vector.tabulate(plotPoints)( i => inputRange._1 + i * (inputRange._2 - inputRange._1) / (plotPoints ))
    val yValues = Vector.tabulate(plotPoints)( i => inputRange._1 + i * (inputRange._2 - inputRange._1) / (plotPoints ))
    val predictedValues = for (x <- xValues; y <- yValues) yield {
        val inputMat = MatrixOps( Vector( Vector(x), Vector(y) ) )
        val outputVec = ModelUtilities.evalModel(optimizer.loweredModel, VectorOps(Vector(x,y)), optimizer.params)
        outputVec(0)
    }
    val actualValues = for (x <- xValues; y <- yValues) yield {
        functionToLearn( MatrixOps( Vector( Vector(x), Vector(y) ) ) )(0)
    }
    
    val errorValues = predictedValues.zip(actualValues).map { case (pred, actual) => (pred - actual) }
    
    /*-- Print it to a CSV file --*/
    import java.io._
    val file = new File("project3_solutions/results/complexFunctionTest.csv")
    file.getParentFile.mkdirs() // Ensure directory exists
    val pwPred = new PrintWriter(file)
    pwPred.write("x,y,predicted_value, actual_value, error\n")
    for (i <- 0 until plotPoints; j <- 0 until plotPoints) {
        val x = xValues(i)
        val y = yValues(j)
        val pred = predictedValues(i * plotPoints + j)
        val actual = actualValues(i * plotPoints + j)
        val error = errorValues(i * plotPoints + j)
        pwPred.write(s"$x,$y,$pred,$actual,$error\n")
    }
    pwPred.close()

    /*-- Create a simple ASCII plot comparing predicted vs actual values --*/
    println("\n=== Model Performance Summary ===")
    val mse = errorValues.map(e => e * e).sum / errorValues.length
    val mae = errorValues.map(e => Math.abs(e)).sum / errorValues.length
    println(f"Mean Squared Error: $mse%.6f")
    println(f"Mean Absolute Error: $mae%.6f")

    /*-- Sample a few points for visual comparison --*/
    println("\n=== Sample Predictions vs Actual ===")
    println("x\t\ty\t\tPredicted\tActual\t\tError")
    println("-" * 70)
    val sampleIndices = Vector(0, plotPoints/4, plotPoints/2, 3*plotPoints/4, plotPoints*plotPoints-1)
    sampleIndices.foreach { idx =>
        val i = idx / plotPoints
        val j = idx % plotPoints
        if (i < plotPoints && j < plotPoints) {
            val x = xValues(i)
            val y = yValues(j)
            val pred = predictedValues(idx)
            val actual = actualValues(idx)
            val error = errorValues(idx)
            println(f"$x%.3f\t\t$y%.3f\t\t$pred%.4f\t\t$actual%.4f\t\t$error%.4f")
        }
    }

    println(s"\nResults saved to: ${file.getAbsolutePath}")
}