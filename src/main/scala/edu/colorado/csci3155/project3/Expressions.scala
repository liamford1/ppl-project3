package edu.colorado.csci3155.project3

trait Expr 

/* The different activation functions we will support */
enum ActivationFunction {
    case ReLU /* Rectified Linear Unit */
    case Sigmoid /* Sigmoid function */
    case Tanh /* Hyperbolic Tangent */
}

/* Different types of expressions in our language */
case class ScalarConst(value: Double ) extends Expr /* A constant scalar */
case class ScalarInput(id: Int)  extends Expr /* Input vector of given id */
case class ScalarAdd(inputs: Vector[Expr]) extends Expr /* Sum up all the elements from the inputs to produce a scalar */
case class ScalarMul(inputs: Vector[Expr]) extends Expr /* Product of a list of expressions to produce a scalar */
case class ScalarParam(id: Int) extends Expr /* A parameter scalar with a given name */
case class Activation(f: ActivationFunction, inputs: Vector[Expr]) extends Expr /* Application of an activation function to an expression */
case class Softmax(inputs: Vector[Expr]) extends Expr /* Softmax over a list of expressions */
case class VCat(inputs: Vector[Expr]) extends Expr /* Collect a vector of expressions into a single vector */


object ModelUtilities {

    def evalModel(mdl: Expr, inputs: VectorOps, params: VectorOps):  Vector[Double] = {
            /* TODO: complete this function according to the documentation provided to you. 
            * 
            * Evaluate the model 'mdl' given the input vector 'inputs' and the
            * parameter map 'params'. 
            * 
            * VectorOps is a simple wrapper around a vector of doubles implemented in the file
            * LinearAlgebra.scala
            *
            * The result of evaluating the model is a vector of double.
            *
            */

            mdl match {
                case ScalarInput(id) => Vector(inputs(id)) // get the input value and make a vector
                case ScalarConst(value) => Vector(value) // return the constant value as a single-element vector
                case ScalarParam(id) => Vector(params(id)) // get the parameter value and make a vector
                case ScalarAdd(inps) => {
                    //TODO: Recursively evaluate each input expression, flatten the vector of vectors into a vector and sum the results
                    val v = inps.map(evalModel(_, inputs, params)).flatten
                    Vector(v.sum)
                }
                
                case ScalarMul(inps) => {
                    //TODO: Recursively evaluate each input expression, flatten vector of vectors into a vector and multiply the results
                    val v = inps.map(evalModel(_, inputs, params)).flatten
                    Vector(v.product)
                }

                case Activation(f, inps) => {
                    val v = inps.map(evalModel(_, inputs, params)).flatten // recursively evaluate inputs and flatten the result
                    f match { // apply the activation function element-wise
                        case ActivationFunction.ReLU => v.map { case x => Math.max(0.0D, x) } 
                        case ActivationFunction.Sigmoid => v.map { case x => 1 / (1 + Math.exp(-x)) }
                        case ActivationFunction.Tanh => v.map { case x => Math.tanh(x) }
                    }
                }
                case Softmax(inps) => {
                    //TODO: Recursively evaluate each input expression, flatten the vector of vectors into a single vector, and compute the softmax
                    // For your reference,  to compute softmax given a VectorOps object 'vec_ops', consult the function 'softmax' defined in LinearAlgebra.scala
                    val v = inps.map(evalModel(_, inputs, params)).flatten
                    val vec_ops = VectorOps(v)
                    val result = vec_ops.softmax
                    result.data
                }

                case VCat(inps) => { 
                    val v = inps.map(evalModel(_, inputs, params)).flatten
                    v
                } //TODO: Recursively evaluate each input expression and flatten the vector of vectors into a single vector
            }
        }

        def evalWithJacobian(mdl: Expr, inputs: VectorOps, params: VectorOps): (Vector[Double], Vector[VectorOps]) = {
            /*
            * Evaluate the model 'mdl' given the input vector 'inputs' and the
            * parameter vector 'params', returning both the result of evaluating
            * the model and the gradient of the model output with respect to
            * each parameter in 'params'.
            *
            * The result of evaluating the model is a scalar float, and the
            * gradient is a vector of floats of the same length as 'params'.
            *
            * Note: This is significantly more challenging than evalModel.
            * You will need to implement backpropagation to compute the
            * gradients correctly. It is recommended to define helper functions
            * to handle the recursive structure of expressions.
            */
            // Placeholder implementation; actual implementation would involve backpropagation
            mdl match {
                
                case ScalarInput(id) => ( Vector(inputs(id)), Vector(VectorOps(0.0, params.length)) )
                case ScalarConst(value) => ( Vector(value), Vector(VectorOps(0.0, params.length)) )
                case ScalarParam(id) => ( Vector(params(id)), Vector(VectorOps(0.0, params.length, i => if (i == id) 1.0 else 0.0)) )
                case ScalarAdd(inps) => {
                    val results = inps.map(evalWithJacobian(_, inputs, params))
                    val value = results.map(_._1).flatten.sum
                    val input_jacobians: Vector[VectorOps] = results.map(_._2).flatten
                    val grad = input_jacobians.reduce((g1, g2) =>
                        g1 + g2   
                    )
                    (Vector(value), Vector(grad))
                }

                case ScalarMul(inps) => {
                    val results = inps.map(evalWithJacobian(_, inputs, params))
                    val all_values = results.map(_._1).flatten
                    val value = all_values.product
                    val all_values_with_idx = all_values.zipWithIndex
                    val partial_products = all_values_with_idx.map{ case (v, idx) =>
                        all_values_with_idx.filter(_._2 != idx).map(_._1).product
                    }
                    val input_jacobians: Vector[VectorOps] = results.map(_._2).flatten
                    val grad = input_jacobians.zip(partial_products).map { case (g, p) =>
                        g.scalarMultiply(p)
                    }.reduce ((g1, g2) =>
                        g1 + g2   
                    )
                    (Vector(value), Vector(grad))
                }

                case VCat(inps) => {
                    /* -- evaluate each of the inputs --*/
                    val results = inps.map(evalWithJacobian(_, inputs, params))
                    /*-- extract the values and flatten them --*/
                    val v = results.map(_._1).flatten
                    /*-- extract the jacobians and flatten them --*/
                    val input_jacobians: Vector[VectorOps] = results.map(_._2).flatten
                    (v, input_jacobians) 
                }

                case Activation(f, inps) => {
                    val result = inps.map(evalWithJacobian(_, inputs, params))
                    val v = result.map(_._1).flatten.map {
                        case x => f match {
                            case ActivationFunction.ReLU => Math.max(0.0D, x) 
                            case ActivationFunction.Sigmoid => 1 / (1 + Math.exp(-x))
                            case ActivationFunction.Tanh => Math.tanh(x)
                        }
                    }
                    val input_jacobians: Vector[VectorOps] = result.map(_._2).flatten
                    val grads = input_jacobians.zip(v).map { case (g, v) =>
                        f match {
                            case ActivationFunction.ReLU => {
                                val derivative = if (v > 0) 1.0 else 0.0
                                g.scalarMultiply(derivative)
                            }
                            case ActivationFunction.Sigmoid => {
                                val derivative = v * (1 -v)
                                g.scalarMultiply(derivative)
                            }
                            case ActivationFunction.Tanh => {
                                val derivative = 1 - (Math.pow(v, 2))
                                g.scalarMultiply(derivative)
                            }
                        }
                    }
                    (v, grads) 
                }
                case Softmax(inps) => {
                /*-- 
                    let inputs be z1..,zn
                    softmax(z) = vector( exp(zi) / sum_j exp(zj) ) = w
                    d w_i / d zj = softmax(zi) * ( delta(ij) - softmax(zj) )    
                    d w_i/ d pk = sum_j d w_i / dzj * dzj/dpk
                    1. Create matrix of d wi/d zj
                    2. Crate matrix of dzj/d pk 
                    3. Multiply to get d wi / d pk 
                    4. Extracts the rows corresponding to the output indices
                */   
                val results = inps.map(evalWithJacobian(_, inputs, params))
                val zs = results.map(_._1).flatten
                val input_jacobians: MatrixOps = MatrixOps(results.map(_._2).flatten.map(_.data)) 
                val max_val = zs.max
                val zs_stable = zs.map(z => z - max_val)
                val softmax_vals = {
                    val exps = zs_stable.map(z => Math.exp(z))
                    val den = exps.sum
                    exps.map(x => x / den)
                }
                // println(s"zs: ${zs}, \n Softmax values: ${softmax_vals}")
                val softmax_matrix = MatrixOps(
                    Vector.tabulate(zs.length, zs.length) { (i, j) =>
                        if (i == j) {
                            softmax_vals(i) * (1 - softmax_vals(j))
                        } else {
                            -softmax_vals(i) * softmax_vals(j)
                        }
                    }
                )
                val grad_matrix = softmax_matrix * input_jacobians  
                val grads = (0 until grad_matrix.dims._1).map { i =>
                    VectorOps(grad_matrix.data(i))
                }.toVector

                (softmax_vals, grads)     
                }
            }
        }


}

