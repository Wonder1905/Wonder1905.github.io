---
layout: post
title: "Score centering vs. importance sampling: two ways to read the same mismatch"
date: 2026-11-27
description: How importance sampling and score centering each correct the training-inference mismatch in async RL, what each one leaves behind, and how SC + TIS and regularized score centering combine them.
tags: rl async-rl importance-sampling score-centering
categories: research
related_posts: false
toc:
  sidebar: left
---

<style>mjx-container[jax="CHTML"][display="true"] { overflow-y: hidden; padding: 0.3em 0; }</style>

When score centering was published and made a lot of noise, the first question that crossed my mind was: how did they look at the issue differently from the importance sampling folks?

So in this post I'll discuss the differences. I'll give a very brief background, and then dive into importance sampling, score centering and score centering variants.

#### Background

In async RL, the training engine and the inference engine are separated.

This separation makes training off-policy, with the tokens coming from one distribution and the gradient computed with another. This introduces a training-inference mismatch (TIM), which comes in two types:

1. **Numeric.** The two engines compute slightly different probabilities from the same weights, because of different kernels, different precision, or a quantized sampler. With tedious engineering work it can be minimized.
2. **Staleness.** Since the engines are not tied and waiting for each other, the trainer is often still training on rollouts sampled by an older model. The policy we sample rollouts from is not the policy we train.

#### Notation

- $x$ is the context (the prompt plus the tokens generated so far), and $y$ is the next token.
- $p_\theta(y\mid x)$ is the trainer's probability of $y$, and $q(y\mid x)$ is the sampler's.
- $R(x, y)$ is the reward (or advantage) for choosing $y$.
- $s(y) = \nabla_\theta \log p_\theta(y\mid x)$ is the score.
- $$\mathbb{E}_p[\cdot]$$ and $$\mathbb{E}_q[\cdot]$$ are expectations under $$y \sim p_\theta(\cdot\mid x)$$ and $$y \sim q(\cdot\mid x)$$, respectively, and $$\operatorname{Cov}_q(R, v) = \mathbb{E}_q[(R - \mathbb{E}_q[R])\,v]$$ (and the same with $$p$$).

To keep the equations short, I'll often drop the $(y\mid x)$ and write $R$ for $R(x, y)$.

One simplification to keep in mind is the one-token picture. Everything below looks at a single token $y$ at a fixed context $x$, and takes $R(x, y)$ as given. A real rollout has more going on, namely how $x$ was reached and what was generated after $y$. We come back to that in the RSC section.

#### The gradient we want and the gradient we get

On-policy, the objective is $$J = \mathbb{E}_p[R]$$, with $$y$$ sampled from the trainer $$p_\theta$$.

Differentiate the expectation; $\theta$ sits inside the probabilities:

$$
\nabla_\theta J = \nabla_\theta \sum_y p_\theta(y\mid x)\,R(x,y) = \sum_y \nabla_\theta p_\theta(y\mid x)\,R(x,y) \qquad \text{(1)}
$$

Using the log-derivative trick, we get:

$$
g = \nabla_\theta J = \sum_y p_\theta(y\mid x)\,R(x,y)\,s(y) = \mathbb{E}_{p}\big[R\,s\big] \qquad \text{(2)}
$$

This is $g$, the on-policy gradient we want. In async RL the samples come from $q$, so what we actually compute is:

$$
\hat g = \sum_y q(y\mid x)\,R(x,y)\,s(y) = \mathbb{E}_{q}\big[R\,s\big] \;\neq\; g \qquad \text{(3)}
$$

This is $\hat g$, the async gradient we get. Our goal is to make $\hat g$ as close as possible to $g$.

#### Importance sampling

Importance sampling asks how to turn an expectation over $q$ into an expectation over $p_\theta$. The answer is an accounting identity, and the math is simple:

$$
\mathbb{E}_{y\sim p}\big[f(y)\big] = \sum_y p(y)\,f(y) = \sum_y q(y)\,\frac{p(y)}{q(y)}\,f(y) = \mathbb{E}_{y\sim q}\!\left[\frac{p(y)}{q(y)}\,f(y)\right]
$$

So if we want our gradient to follow the right path, we apply the same accounting to (2), multiplying and dividing each term by $q(y\mid x)$:

$$
g = \sum_y q\,\frac{p_\theta}{q}\,R\,s(y) \qquad \text{(A1)}
$$

and reading the sum as an expectation over $q$, with the ratio $\rho$:

$$
g = \mathbb{E}_{q}\big[\rho\,R\,s\big], \qquad \rho(y)=\frac{p_\theta(y\mid x)}{q(y\mid x)} \qquad \text{(A2)}
$$

In our one-token picture this is exactly (2), so nothing is lost. But $\rho$ introduced another issue: variance. As the off-policiness increases, the ratios get larger, a few tokens dominate the batch, and training stability breaks.

Fear not, we have truncated importance sampling (TIS, [Yao et al., 2025](https://neurips.cc/virtual/2025/126728)) and masked importance sampling (MIS, [Ling Team, 2025](https://arxiv.org/abs/2510.18855)). Both act on the ratio between the trainer's and the sampler's probability. TIS truncates the ratio when it is too big, and MIS masks the token out of the objective when the ratio falls outside a range, whether too big or too small. For simplicity, we'll discuss TIS:

$$
w(y)=\min\big(\rho(y),\,C\big) \qquad \text{(A3)}
$$

Here $C \ge 1$ is the truncation threshold. With this weight, the TIS loss is:

$$
\mathcal{L}_{\text{TIS}} = -\,\mathbb{E}_{q}\Big[\mathrm{sg}\big[w(y)\big]\,R\,\log p_\theta(y\mid x)\Big]
$$

and the gradient it gives, using $q \cdot w = \min(p_\theta, Cq)$:

$$
\hat g_{\text{TIS}} = \mathbb{E}_{q}\big[w\,R\,s\big] = \sum_y \min\big(p_\theta,\,C\,q\big)\,R\,s(y) \qquad \text{(A4)}
$$

Now, we are safe, well… not quite. Clipping changed the weights, so $$\hat g_{\text{TIS}}$$ is not $$g$$ anymore. To see the gap, write $$\min(p_\theta, Cq) = p_\theta - (p_\theta - Cq)_+$$, where $$(z)_+ = \max(z, 0)$$ is zero for every token that isn't clipped:

$$
\hat g_{\text{TIS}} = \underbrace{\sum_y p_\theta\,R\,s(y)}_{g \text{ from (2)}} \;-\; \underbrace{\sum_y \big(p_\theta-C\,q\big)_+\,R\,s(y)}_{\text{missing share of the clipped tokens}} \qquad \text{(A5)}
$$

The first sum is $g$, and the second is the price. TIS reduced the variance and stabilized training, but every clipped token now counts for less than it should, and we are once again away from $g$.

#### Score centering

Score centering attacks the TIM problem a bit differently. It starts from a basic fact of policy gradients, that the score has zero expectation under the policy it comes from.

$$
\mathbb{E}_{p}[s] = \sum_y p_\theta\,\nabla_\theta\log p_\theta = \sum_y \nabla_\theta p_\theta = \nabla_\theta \sum_y p_\theta = \nabla_\theta 1 = 0 \qquad \text{(B1)}
$$

This is why a constant reward teaches nothing on-policy, and why subtracting a baseline from the reward doesn't change the expected gradient ([Williams, 1992](https://link.springer.com/article/10.1007/BF00992696); [Sutton et al., 1999](https://web.eecs.umich.edu/~baveja/Papers/PolicyGradientNIPS99.pdf)).

Under $q$, this no longer holds. The weights in front no longer match the distribution inside the log, so a constant reward $R = c$ gives:

$$
\mathbb{E}_{q}[c\,s] = c\,\bar s, \qquad \bar s=\sum_y q\,\nabla_\theta\log p_\theta = -\nabla_\theta H(q,\,p_\theta) \;\neq\; 0 \qquad \text{(B2)}
$$

$\bar s$ is the expected score under the sampler, and also minus the gradient of the cross-entropy loss with $q$ as the teacher. So with no signal at all, $\hat g$ still moves the model. With $c > 0$ it does SFT toward the sampler, and with $c < 0$ it pushes the model away from the sampler.

So there is a drift. To isolate it, we split $\hat g$ with the identity $\mathbb{E}[AB] = \mathbb{E}[A]\,\mathbb{E}[B] + \operatorname{Cov}(A, B)$:

$$
\hat g = \mathbb{E}_{q}[R\,s] = \mathbb{E}_{q}[R]\;\bar s + \operatorname{Cov}_{q}(R,\,s) \qquad \text{(B3)}
$$

and the same on $g$, where (B1) kills the first term:

$$
g = \mathbb{E}_{p}[R\,s] = \mathbb{E}_{p}[R]\cdot\underbrace{\mathbb{E}_{p}[s]}_{=\,0} + \operatorname{Cov}_{p}(R,\,s) = \operatorname{Cov}_{p}(R,\,s) \qquad \text{(B4)}
$$

Subtracting the two:

$$
\hat g-g = \underbrace{\mathbb{E}_{q}[R]\;\bar s}_{\text{error 1}} + \underbrace{\operatorname{Cov}_{q}(R,\,s)-\operatorname{Cov}_{p}(R,\,s)}_{\text{error 2}} \qquad \text{(B5)}
$$

And now we can discuss the two errors.

**Error 1, the drift.** This is the constant-reward effect from (B2), with the mean reward $\mathbb{E}_q[R]$ in the role of $c$. If $\mathbb{E}_q[R]$ is positive the trainer is pulled toward the sampler, and if it is negative the trainer is pushed away from it.

**Error 2, the wrong weighting.** The signal itself is distorted, because $\hat g$ measures the covariance under $q$, while $g$ measures it under $p_\theta$. To see it in one sum, write both covariances over the same reward deviation. For $\operatorname{Cov}_p$ this is allowed by (B1), since subtracting a constant $c$ from $R$ only adds $$-c\,\mathbb{E}_p[s] = 0$$.

$$
\operatorname{Cov}_{q}(R,\,s) = \sum_y q\,\big(R-\mathbb{E}_{q}[R]\big)\,s(y), \qquad \operatorname{Cov}_{p}(R,\,s) = \sum_y p_\theta\,\big(R-\mathbb{E}_{q}[R]\big)\,s(y)
$$

So error 2 is a single sum:

$$
\text{error 2} = \sum_y \big(q-p_\theta\big)\,\big(R-\mathbb{E}_{q}[R]\big)\,s(y)
$$

Each token's signal is counted with the sampler's weight $q$ instead of the trainer's $p_\theta$.

Score centering goes after error 1. I think there are several reasons they picked error 1 over error 2, and these are my two strongest leads:

- **The drift can't tell good tokens from bad.** It is the same push whichever token was sampled.
- **It is cheap to remove exactly.** $\bar s$ needs only $q$ and $p_\theta$ over the vocabulary. The trainer computes $p_\theta$ itself, and the sampler can return $q$ (in practice its top-k, as we'll see).

Removing it takes one subtraction, of $\bar s$ from every score. Since $\bar s$ is the same vector for every $y$, $\mathbb{E}_q[s - \bar s] = \bar s - \bar s = 0$, and:

$$
\hat g_{\text{SC}} = \mathbb{E}_{q}\big[R\,(s-\bar s)\big] = \mathbb{E}_{q}[R]\cdot\underbrace{\mathbb{E}_{q}[s-\bar s]}_{=\,0} + \operatorname{Cov}_{q}(R,\,s-\bar s) = \operatorname{Cov}_{q}(R,\,s) \qquad \text{(B6)}
$$

Subtracting (B4) shows that only error 2 is left:

$$
\hat g_{\text{SC}}-g = \underbrace{0}_{\text{error 1}} + \underbrace{\operatorname{Cov}_{q}(R,\,s)-\operatorname{Cov}_{p}(R,\,s)}_{\text{error 2}} \qquad \text{(B7)}
$$

Error 1 is removed exactly, and error 2 is untouched, because subtracting the same vector from every score can't change a covariance.

As a loss, score centering is:

$$
\mathcal{L}_{\text{SC}} = -R\Big(\log p_\theta(y\mid x) - \sum_v \mathrm{sg}\big[q(v\mid x)\big]\,\log p_\theta(v\mid x)\Big) \qquad \text{(B8)}
$$

The paper computes the sum over the vocabulary with an efficient top-k approximation ($k = 128$ by default), which we'll put aside.

#### What about error 2?

The paper is open about leaving it, in its Limitations section:

> Score centering cancels drift, but the remaining update measures the covariance between reward and score under the sampler rather than the trainer (Equation 5). This mismatch matters under severe staleness, where score centering performs best when composed with importance sampling (Section 5.3).

We saw that error 2 is a per-token problem, where each token is counted with the weight $q$ instead of $p_\theta$. And a per-token correction of the weights is exactly what importance sampling is. So the first way to reduce error 2 is to bring TIS back, on top of score centering. The second, regularized score centering, comes from a follow-up paper and works from the other side, by keeping the trainer close to the sampler.

#### SC + TIS

The paper itself proposes this combination (Appendix A.2). Let's see what it does to each error.

**TIS alone.** (A5) already gives the gap: $\hat g_{\text{TIS}} - g = -\sum_y (p_\theta - Cq)_+\,R\,s$. Write $R = \mathbb{E}_q[R] + (R - \mathbb{E}_q[R])$ inside that sum, and it splits into the two errors:

$$
\hat g_{\text{TIS}}-g = \underbrace{-\,\mathbb{E}_{q}[R]\sum_y \big(p_\theta-C\,q\big)_+\,s(y)}_{\text{error 1}} \;\; \underbrace{-\sum_y \big(p_\theta-C\,q\big)_+\,\big(R-\mathbb{E}_{q}[R]\big)\,s(y)}_{\text{error 2}} \qquad \text{(C1)}
$$

Both errors now sit on the clipped tokens only. But error 1 is not zero. Clipping brought the drift back, and this is where score centering comes in.

**SC on top of TIS.** Score centering subtracts the expectation of whatever the update uses. With TIS the update uses $w\,s$, so it subtracts $\mathbb{E}_q[w\,s]$:

$$
\hat g_{\text{SC+TIS}} = \mathbb{E}_{q}\Big[R\,\big(w\,s-\mathbb{E}_{q}[w\,s]\big)\Big] \qquad \text{(C2)}
$$

The weight sits inside the expectation. What has to be cancelled is the mean of $$w\,s$$, so it is $$\mathbb{E}_q[w\,s]$$, not $$w(y)\,\bar s$$. By (B1), $$\mathbb{E}_q[w\,s] = \sum_y \min(p_\theta, Cq)\,s = -\sum_y (p_\theta - Cq)_+\,s$$, so what gets subtracted, $$\mathbb{E}_q[R] \cdot \mathbb{E}_q[w\,s]$$, is exactly error 1 of (C1). Only error 2 is left:

$$
\hat g_{\text{SC+TIS}}-g = \underbrace{0}_{\text{error 1}} \;\; \underbrace{-\sum_y \big(p_\theta-C\,q\big)_+\,\big(R-\mathbb{E}_{q}[R]\big)\,s(y)}_{\text{error 2}} \qquad \text{(C3)}
$$

Error 1 is back at 0, even with clipped ratios.

##### SC + TIS vs. SC alone

Both are left with error 2 only, and it is the same sum in both, $\sum_y \text{coefficient} \cdot (R - \mathbb{E}_q[R])\,s$. Only the coefficient of each token differs:

| Token                           | SC alone           | SC + TIS            |
| ------------------------------- | ------------------ | ------------------- |
| Not clipped, $p_\theta \le Cq$  | $q - p_\theta$     | $0$                 |
| Clipped, $p_\theta > Cq$        | $-(p_\theta - q)$  | $-(p_\theta - Cq)$  |

For tokens that aren't clipped, TIS uses the exact ratio, so the coefficient drops to 0. For clipped tokens, both coefficients are negative, and since $C \ge 1$ means $Cq \ge q$, the SC + TIS coefficient is smaller in magnitude, closer to 0.

**What we can say**

- In SC + TIS, every token's term of error 2 is either removed or shrunk, compared with SC alone.
- If no token is clipped, SC + TIS has no error 2 at all, while SC alone still has it.
- In the worst case, error 2 is smaller in SC + TIS than in SC alone.

**What we can't say**

That SC + TIS has a smaller error 2 than SC alone in every single case. Error 2 is a sum of vectors, and terms can cancel.

So the two fit together. TIS corrects the weight of every token that isn't clipped, and score centering removes the drift that the clipped ones bring back. What is left of error 2 sits on the clipped tokens only. But the further the trainer moves from the sampler, the more tokens get clipped, and the more each of them loses. Which leads to the second idea: don't let the trainer move that far.

#### Regularized score centering

[Regularized Score Centering](https://arxiv.org/abs/2611.21791) (RSC, Bai et al., 2026) does exactly that, with a reverse KL penalty toward the sampler. It adds the penalty to score centering, and TIS is optional. With TIS, the update is (C2) minus $\beta$ times the gradient of the penalty:

$$
\hat g_{\text{RSC}} = \mathbb{E}_{q}[R\,(w\,s-\mathbb{E}_{q}[w\,s])] \;-\; \beta\,\nabla_\theta \mathrm{KL}(p_\theta\,\|\,q) \qquad \text{(D1)}
$$

Without TIS, set $w = 1$. (The RSC paper can also cap the ratio $p_\theta/q$ inside the penalty; we keep it uncapped.)

The penalty itself is not new. Prime Intellect's prime-rl added the same kind of term, a reverse KL that keeps the trainer close to the sampler, almost a year ago ([PR #1404](https://github.com/PrimeIntellect-ai/prime-rl/pull/1404), December 2025). There it sits on top of importance sampling. What RSC does is put it on top of score centering.

In error terms, the first part is (C3) as it stands, and the penalty adds a third term:

$$
\hat g_{\text{RSC}}-g = \underbrace{0}_{\text{error 1}} \;\; \underbrace{-\sum_y \big(p_\theta-C\,q\big)_+\,\big(R-\mathbb{E}_{q}[R]\big)\,s(y)}_{\text{error 2, as in SC + TIS}} \;-\; \underbrace{\beta\,\nabla_\theta \mathrm{KL}(p_\theta\,\|\,q)}_{\text{a deliberate bias}} \qquad \text{(D2)}
$$

So RSC knowingly adds a bias. Why pay it? Two reasons.

First, what is left of error 2 grows with the distance between $p_\theta$ and $q$, as more tokens get clipped. Staying close keeps it small.

Second, something our math skipped. We judged every token $y$ by its reward $R$, but that reward was earned by what the sampler wrote after $y$, in a context $x$ that the sampler also wrote. The trainer would have continued differently, so the same token could deserve a different reward. TIS and score centering only correct the current token, so neither can fix this. The one thing that helps is keeping the trainer close to the sampler, so that the two would continue in a similar way. This is the reason the RSC paper itself gives.

One thing bothered me here. The score centering paper set out to remove a drift toward the sampler, and now we add a pull toward the sampler on purpose? My answer is that the difference is who controls it. The drift's sign and strength are set by the mean reward $\mathbb{E}_q[R]$, which we don't control. The KL pull is always toward the sampler, with a strength $\beta$ that we choose.

#### Summary

So how did they look at the issue differently? Importance sampling asks how to reweight the samples, and fixes the whole expectation in one move. Score centering asks what the error is made of, and finds two errors of a different nature: a drift that is blind to which token was sampled, and a wrong weighting of the signal. I think the main thing to take from it is how it reads the gap, not whether it beats importance sampling.

Let's recap. We started from the naive off-policy gradient and went looking for something closer to the on-policy one. First came importance sampling. Mathematically it is exactly the on-policy gradient, but its variance is high and training is not stable. TIS clips the ratios and brings the stability back, but every clipped token loses part of its weight, and the drift comes back with it. Score centering removes the drift exactly, but leaves error 2 untouched. SC + TIS does both, with no drift and error 2 only on the clipped tokens. RSC adds one more thing, a small bias that we choose, to keep the trainer close to the sampler so that what is left stays small. The more stale the rollouts, the more error 2 matters, and the more these variants pay off.

#### References

- [Score Centering Stabilizes Off-policy Reinforcement Learning](https://arxiv.org/abs/2609.20807) (Marek and Ryabinin, 2026)
- [Regularized Score Centering](https://arxiv.org/abs/2611.21791) (Bai et al., 2026)
- [prime-rl PR #1404: Add geo-rs and some other rl algo options](https://github.com/PrimeIntellect-ai/prime-rl/pull/1404) (PrimeIntellect, December 2025)
- [On the Rollout-Training Mismatch in Modern RL Systems](https://neurips.cc/virtual/2025/126728) (Yao et al., 2025), the origin of TIS for LLM RL
- [Every Step Evolves: Scaling Reinforcement Learning for Trillion-Scale Thinking Model](https://arxiv.org/abs/2510.18855) (Ling Team, 2025), the IcePop paper, the source of MIS
- [Simple statistical gradient-following algorithms for connectionist reinforcement learning](https://link.springer.com/article/10.1007/BF00992696) (Williams, 1992)
- [Policy Gradient Methods for Reinforcement Learning with Function Approximation](https://web.eecs.umich.edu/~baveja/Papers/PolicyGradientNIPS99.pdf) (Sutton et al., 1999)
