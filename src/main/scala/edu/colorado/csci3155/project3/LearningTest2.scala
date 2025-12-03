package edu.colorado.csci3155.project3
/*--
  Train a neural network on the MNIST dataset using the Optimizer class.
  This is just to check the performance.
--*/

@main def LearningTest2(): Unit = {
    // Read MNIST data from CSV files in the data folder
    import scala.io.Source
    
    def parseImagesAndLabelsFromCSV(filename: String): (Vector[Vector[Vector[Double]]], Vector[Int]) = {
        val source = Source.fromFile(s"data/$filename")
        val lines = source.getLines().drop(1).toVector // Skip header row
        source.close()
        
        val imagesAndLabels = lines.map { line =>
            val values = line.split(",").map(_.toDouble)
            val label = values.head.toInt 
            val pixels = values.tail.map(_ / 255.0).toVector 
            // Reshape flat vector into 14x14 image
            val image = pixels.grouped(14).toVector
            (image, label)
        }
        
        (imagesAndLabels.map(_._1), imagesAndLabels.map(_._2))
    }
    
    println("Loading MNIST data from CSV files...")
    val (trainImages, trainLabels) = parseImagesAndLabelsFromCSV("mnist_train.csv")
    val (testImages, testLabels) = parseImagesAndLabelsFromCSV("mnist_test.csv")

    println(s"Loaded ${trainImages.length} training images and ${testImages.length} test images.")

    // Define a simple neural network model for MNIST classification
    val network: MatrixExpr = {
        val inputs = MatrixInputs(0, 49, 1) 
        val W1 = MatrixParams(0, 10, 49) 
        val b1 = MatrixParams(1, 10, 1) 
        val W2 = MatrixParams(2, 10, 10)
        val b2 = MatrixParams(3, 10, 1)
        val hiddenLayer1 = MatrixActivation(
            ActivationFunction.ReLU,
            MatrixAdd(MatrixMul(W1, inputs), b1)
        )
        val hiddenLayer2 = MatrixActivation(ActivationFunction.ReLU, MatrixAdd(MatrixMul(W2, hiddenLayer1), b2))
        val trp = MatrixTranspose(hiddenLayer2)
        MatrixSoftmax(trp)
    }

    val optimizer = new Optimizer(network, seed=42)
    val numEpochs = 1000
    val batchSize = 4

    println("Starting training...")
    def make_batch(batchSize: Int): (Vector[ModelInputs], Vector[Vector[Double]]) = {
        val indices = scala.util.Random.shuffle((0 until trainImages.length).toList).take(batchSize)
        val inputs: Vector[ModelInputs] = indices.map { idx =>
            Map ( 0 -> MatrixOps(trainImages(idx).flatten.map(v => Vector(v))) )
        }.toVector
        val targets: Vector[Vector[Double]] = indices.map { idx =>
            Vector.tabulate(10)(k => if (k == trainLabels(idx)) 1.0 else 0.0)
        }.toVector
        (inputs, targets)
    }

    for (epoch <- 1 to numEpochs) {
        val (batchInputs, batchTargets) = make_batch(batchSize)
        optimizer.step(batchInputs, batchTargets)
        if (epoch % 50 == 0) { // Print loss every epoch
            val loss = optimizer.computeLoss(batchInputs, batchTargets)
            println(s"Epoch $epoch, Loss: $loss")
        }
    }
    
    // Evaluate on test set
    var correct = 0
    val predictions = scala.collection.mutable.ArrayBuffer[(Int, Int, Int)]() // (actual, predicted, correct?)
    
    for (i <- testImages.indices) {
        val inputMap: ModelInputs = Map ( 0 -> MatrixOps(testImages(i).flatten.map(v => Vector(v))) )
        val outputValues: Vector[Double] = ModelUtilities.evalModel(optimizer.loweredModel, VectorOps(inputMap(0).data.flatten), optimizer.params)
        val predictedLabel = outputValues.zipWithIndex.maxBy(_._1)._2
        val actualLabel = testLabels(i)
        predictions += ((actualLabel, predictedLabel, if (predictedLabel == actualLabel) 1 else 0))
        if (predictedLabel == actualLabel) {
            correct += 1
        }
    }
    val accuracy = correct.toDouble / testImages.length
    
    /*-- Print results to a CSV file --*/
    import java.io._
    val file = new File("project3_solutions/results/mnist_predictions.csv")
    file.getParentFile.mkdirs() // Ensure directory exists
    val pwPred = new PrintWriter(file)
    pwPred.write("index,actual_label,predicted_label,correct\n")
    for (i <- predictions.indices) {
        val (actual, predicted, isCorrect) = predictions(i)
        pwPred.write(s"$i,$actual,$predicted,$isCorrect\n")
    }
    pwPred.close()
    
    /*-- Create a simple performance summary --*/
    println("\n=== MNIST Classification Performance Summary ===")
    println(f"Test Set Accuracy: $accuracy%.4f ($correct/${testImages.length})")
    
    // Calculate per-digit accuracy
    val perDigitStats = (0 until 10).map { digit =>
        val digitPreds = predictions.filter(_._1 == digit)
        val digitCorrect = digitPreds.count(_._3 == 1)
        val digitTotal = digitPreds.length
        (digit, digitCorrect, digitTotal, if (digitTotal > 0) digitCorrect.toDouble / digitTotal else 0.0)
    }
    
    println("\n=== Per-Digit Accuracy ===")
    println("Digit\tCorrect\tTotal\tAccuracy")
    println("-" * 40)
    perDigitStats.foreach { case (digit, correct, total, acc) =>
        println(f"$digit\t$correct\t$total\t$acc%.4f")
    }
    
    /*-- Sample a few predictions for visual comparison --*/
    println("\n=== Sample Predictions ===")
    println("Index\tActual\tPredicted\tCorrect?")
    println("-" * 40)
    val sampleIndices = Vector(0, testImages.length/4, testImages.length/2, 3*testImages.length/4, testImages.length-1)
    sampleIndices.foreach { idx =>
        if (idx < predictions.length) {
            val (actual, predicted, isCorrect) = predictions(idx)
            val status = if (isCorrect == 1) "✓" else "✗"
            println(s"$idx\t$actual\t$predicted\t\t$status")
        }
    }
}