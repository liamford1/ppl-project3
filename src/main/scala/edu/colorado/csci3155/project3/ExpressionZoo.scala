package edu.colorado.csci3155.project3
/* -- 
  Define some example expressions representing small neural networks for testing our code.
--*/
object ExpressionZoo {
    def dot(v1: Vector[Expr], v2: Vector[Expr]): Expr = {
        /* --
        * Create an expression that represents the dot product of two vectors of expressions.
        --*/
        require(v1.length == v2.length, "Vectors must be of the same length for dot product")
        ScalarAdd(
            v1.zip(v2).map { case (e1, e2) => ScalarMul(Vector(e1, e2)) }
        )
    }

    def smallNetworkA(): (Expr, Int, Int, Int) = {
        /* --
        * Create a small neural network expression that takes two inputs,
        * has four parameters, and produces one output.
        --*/

        val inputs = Vector(ScalarInput(0), ScalarInput(1))
        val params1 = Vector(ScalarParam(0), ScalarParam(1))
        val params2 = Vector(ScalarParam(2), ScalarParam(3))
    
        val l11_pre = dot(inputs, params1)
        val l12_pre = dot(inputs, params2) 
        val output= Softmax(Vector(
            Activation(ActivationFunction.ReLU, Vector(l11_pre)),
            Activation(ActivationFunction.Tanh, Vector(l12_pre))
        ))
        
        (output, 4, 2, 2) /* -- 7 parameters, 2 inputs, 1 output -- */
    }

    def smallNetworkB(): (Expr, Int, Int, Int) = {
        /* --
        * Create a small neural network expression that takes three inputs,
        * has six parameters, and produces two outputs.
        --*/

        val inputs = Vector(ScalarInput(0), ScalarInput(1), ScalarInput(2))
        val params1 = Vector(ScalarParam(0), ScalarParam(1), ScalarParam(2))
        val params2 = Vector(ScalarParam(3), ScalarParam(4), ScalarParam(5))
        val bias1 = ScalarParam(6)
        val bias2 = ScalarParam(7)
        val output1_pre = dot(inputs, params1) 
        val output2_pre = dot(inputs, params2) 
        val output_pre = Activation(ActivationFunction.Sigmoid, Vector(
            ScalarAdd(Vector(output1_pre, bias1)),
            ScalarAdd(Vector(output2_pre, bias2))
        ))
        (Softmax(Vector(output_pre)), 8, 3, 2) /* -- 8 parameters, 3 inputs, 1 output -- */
    }





}