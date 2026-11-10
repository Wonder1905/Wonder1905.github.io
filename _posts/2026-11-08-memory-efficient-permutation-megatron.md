---
layout: post
title: "Free memory in MoE training: the memory-efficient permutation trick"
date: 2026-11-08
description: How Megatron Core applies the routing weights before the experts' second linear layer, so the expert outputs no longer have to be kept for the backward pass.
tags: megatron moe memory optimization
categories: research
related_posts: false
toc:
  sidebar: left
---

<style>mjx-container[jax="CHTML"][display="true"] { overflow-y: hidden; padding: 0.3em 0; }</style>

Memory is one of the main hurdles in training large language models, which makes memory reduction a highly desirable goal. However, most memory reduction techniques pay for the saved memory with something else: activation recomputation pays with extra compute, and offloading pays with transfer bandwidth. The most valuable ones are those that cost very little.

Section 4.1.2 of [Scalable Training of Mixture-of-Experts Models with Megatron Core](https://arxiv.org/pdf/2603.07685) describes one: Memory-Efficient Permutation. A one-line algebraic rearrangement removes the need to keep an intermediate tensor for the backward pass. The routing weights are still applied, just at a different point, so it adds little extra compute. For DeepSeek-V3, the paper reports a substantial reduction in activation memory.

This writeup walks through the math behind it, step by step. I assume basic familiarity with Mixture-of-Experts models, although most of the basics are covered here.

#### The optimization at a glance

Each expert $i$ is a two-layer MLP with weights $W_1^{(i)}$, $W_2^{(i)}$ and an activation $\varphi$, here SwiGLU:

$$
\mathcal{E}_i(x) = W_2^{(i)}\, \varphi\!\left(W_1^{(i)} x\right)
$$

$\mathcal{T}(x)$ is the set of $k$ experts the router picks for token $x$, $p_i$ is the routing weight of expert $i$, and $y$ is the layer output.

In the standard form, the routing weight scales each expert's output, after the expert has run:

$$
y = \sum_{i \in \mathcal{T}(x)} p_i \cdot W_2^{(i)}\, \varphi\!\left(W_1^{(i)} x\right) \qquad (1)
$$

In Memory-Efficient Permutation, the routing weight scales the activation, before the second linear layer:

$$
y = \sum_{i \in \mathcal{T}(x)} W_2^{(i)} \left(p_i \cdot \varphi\!\left(W_1^{(i)} x\right)\right) \qquad (2)
$$

Since $W_2^{(i)}$ is linear and, as we assume, has no bias term, (1) and (2) are mathematically equivalent. Applying $p_i$ earlier lowers peak memory, because the router's backward pass no longer needs the expert outputs to be kept.

#### MoE preliminaries

In an MoE layer, a router scores every token against every expert and sends it to its top-$k$ experts. Tokens are first permuted so that all tokens bound for the same expert sit together. Each expert's output is multiplied by its routing weight, then unpermuted back to the original token order and summed.

##### Forward pass

The equations follow one token $x$ and one of its $k$ chosen experts, so from here on we drop the expert index $i$, except in the sum over the $k$ experts: $W_1$ and $W_2$ are that expert's weights. The shapes on the right are per token:

$$
\begin{aligned}
s &= W_r\,x, && x \in \mathbb{R}^{H},\;\; W_r \in \mathbb{R}^{E \times H},\;\; s \in \mathbb{R}^{E} \\
p &= \mathrm{TopK}(\sigma(s)), && p \in \mathbb{R}^{k} \\
z &= W_1\,x, && W_1 \in \mathbb{R}^{2F \times H},\;\; z \in \mathbb{R}^{2F} \\
e &= W_2\,\varphi(z), && \varphi(z) \in \mathbb{R}^{F},\;\; W_2 \in \mathbb{R}^{H \times F},\;\; e \in \mathbb{R}^{H} \\
y &= \sum_{i \in \mathcal{T}(x)} p_i\, e_i, && y \in \mathbb{R}^{H}
\end{aligned}
$$

$s$ holds the router logits over all $E$ experts, and $\sigma$ is the router's score function (sigmoid, softmax, etc.). $p$ holds the $k$ routing weights; in the expert's formulas below, $p$ is the weight of the expert we follow.

$H$ is the hidden size and $F$ the expert's inner width. With SwiGLU, $z$ has two halves of width $F$, and $\varphi$ multiplies the SiLU of one half by the other, so $\varphi(z)$ is $F$ wide.

##### Backward pass

We need three gradients of the training loss $L$: $\partial L / \partial W_2$, $\partial L / \partial W_r$ and $\partial L / \partial W_1$. Each starts from $\partial L / \partial y$, which arrives from the next layer. The formulas are per token; the full gradients are sums over all tokens. Any tensor a formula reads must be kept in memory from the forward pass, or recomputed.

**For $W_2$**, the gradient goes back from $y$ through the multiplication by $p$:

$$
\frac{\partial L}{\partial W_2} = \frac{\partial L}{\partial e}\, \varphi(z)^{\top}
$$

where:

$$
\frac{\partial L}{\partial e} = p \cdot \frac{\partial L}{\partial y}
$$

Thus:

$$
\frac{\partial L}{\partial W_2} = \left(p \cdot \frac{\partial L}{\partial y}\right) \varphi(z)^{\top}
$$

**For $W_r$**, the gradient goes back from $y$ through the routing weights $p$ and the router logits $s$:

$$
\frac{\partial L}{\partial W_r} = \frac{\partial L}{\partial s}\, x^{\top}
$$

where:

$$
\begin{aligned}
\frac{\partial L}{\partial s} &= \left(\frac{\partial p}{\partial s}\right)^{\!\top} \frac{\partial L}{\partial p} \\
\frac{\partial L}{\partial p} &= \left(\frac{\partial L}{\partial y}\right)^{\!\top} e
\end{aligned}
$$

$\partial L / \partial p$ has one entry per chosen expert; the second line is the entry for our expert. Thus:

$$
\frac{\partial L}{\partial W_r} = \left(\frac{\partial p}{\partial s}\right)^{\!\top} \left(\left(\frac{\partial L}{\partial y}\right)^{\!\top} e\right) x^{\top}
$$

**For $W_1$**, the gradient continues from $\partial L / \partial e$ above, back through $W_2$ and the activation:

$$
\frac{\partial L}{\partial W_1} = \frac{\partial L}{\partial z}\, x^{\top}
$$

where:

$$
\frac{\partial L}{\partial z} = \left(\frac{\partial \varphi}{\partial z}\right)^{\!\top} W_2^{\top}\, \frac{\partial L}{\partial e}
$$

Thus:

$$
\frac{\partial L}{\partial W_1} = \left(\left(\frac{\partial \varphi}{\partial z}\right)^{\!\top} W_2^{\top}\left(p \cdot \frac{\partial L}{\partial y}\right)\right) x^{\top}
$$

$\partial \varphi / \partial z$ is the $F \times 2F$ Jacobian of SwiGLU, and it is computed from $z$.

The forward pass must save these tensors for the backward pass: $x,\ z,\ \varphi(z),\ e,\ p,\ \sigma(s)$.

#### Memory-Efficient Permutation

Memory-Efficient Permutation aims to remove one of the saved tensors above, while keeping every gradient mathematically the same. To do so, the authors change the forward pass in one place: $p$ multiplies the activation $\varphi(z)$ before $W_2$, instead of multiplying the expert output $e$ after it. The router computes $s$ and $p$ exactly as before.

$$
\begin{aligned}
z &= W_1\,x \\
h &= p \cdot \varphi(z) \\
e' &= W_2\,h \\
y &= \sum_{i \in \mathcal{T}(x)} e'_i
\end{aligned}
$$

Each expert now outputs $e' = W_2(p \cdot \varphi(z)) = p \cdot e$, so the step that sums the $k$ expert outputs no longer multiplies by $p$.

##### Effect on the backward pass

All three gradients keep their values. $\partial L / \partial W_1$ comes out as before, and $\partial L / \partial W_2$ now reads $h$ instead of $\varphi(z)$, which has the same size. The main change is how $\partial L / \partial W_r$ is computed: it no longer reads $e$.

**For $W_r$**, the gradient now goes back from $y$ through $W_2$ and $h$ to $p$, and then through $s$ as before:

$$
\frac{\partial L}{\partial W_r} = \frac{\partial L}{\partial s}\, x^{\top}
$$

where:

$$
\begin{aligned}
\frac{\partial L}{\partial s} &= \left(\frac{\partial p}{\partial s}\right)^{\!\top} \frac{\partial L}{\partial p} \\
\frac{\partial L}{\partial p} &= \left(\frac{\partial L}{\partial h}\right)^{\!\top} \varphi(z) \\
\frac{\partial L}{\partial h} &= W_2^{\top}\, \frac{\partial L}{\partial y}
\end{aligned}
$$

Thus:

$$
\frac{\partial L}{\partial W_r} = \left(\frac{\partial p}{\partial s}\right)^{\!\top} \left(\left(W_2^{\top} \frac{\partial L}{\partial y}\right)^{\!\top} \varphi(z)\right) x^{\top}
$$

Note that although this expression for $\partial L / \partial W_r$ differs from the standard one, both give the same value (leaving floating-point artifacts aside). The only gradient that needed $e$ no longer depends on it, so there is no need to save $e$ during the forward pass for the backward pass. The authors claim a total saving of about 26.3 GB of activation memory per GPU, although they do not state the sequence length or micro-batch size behind this number.

The paper notes that $\varphi(z)$ is not saved either, thanks to a fused SwiGLU kernel: its backward recomputes $\varphi(z)$ on the fly from $z$, which is kept anyway for the activation's own backward, so no extra buffer is needed.

#### Summary

Memory-Efficient Permutation shows how a small mathematical rearrangement can keep large tensors out of memory. Unlike most memory reduction techniques, it comes at little cost: it needs no offloading to the host and no lower precision, only a close look at which tensors the backward pass actually reads. The Megatron team sees enough value in it to make it the default path for MoE experts: it has been built in since [Megatron Core v0.13](https://github.com/NVIDIA/Megatron-LM/commit/2659630721ac87237c8cb772b1c2f1b34176f443), with no flag to turn it off.

P.S. If you are curious where the name Memory-Efficient Permutation comes from, see the Appendix.

<hr style="width: 20%; margin: 2.5rem auto; border: 0; border-top: 1px solid currentColor; opacity: 0.3;">

#### Appendix: where the name comes from

As described in MoE preliminaries, tokens are permuted before the experts and unpermuted after them. In Megatron, the multiplication by the routing weights used to be part of the unpermute step: while moving each expert output back to its token's position, unpermute multiplied it by its routing weight $p_i$ and summed the $k$ results. Since $\partial L / \partial p$ reads the expert output $e$, unpermute had to keep the expert outputs in memory until the backward pass.

Memory-Efficient Permutation takes the multiplication out of unpermute. The permute step now reorders the routing weights along with the tokens, so each copy of a token reaches its expert together with its own $p_i$. The expert does the multiplication, and unpermute only moves the outputs back and sums them. Because the change is made in the permute and unpermute steps, it is called Memory-Efficient Permutation. Section 4.3.3 of the paper describes the two steps this way.
