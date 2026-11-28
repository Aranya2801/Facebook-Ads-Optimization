from .policies import (Uniform, EpsilonGreedy, UCB1, UCBTuned, KLUCB, ThompsonSampling,
                       ExploreThenCommit, DiscountedThompson, DiscountedUCB, LinUCB,
                       DEFAULT_POLICIES)
from .environments import BernoulliEnv, ClickMatrixEnv, LogDrivenEnv, AbruptChangeEnv
from .simulate import run, summarise, run_contextual
from .bounds import bernoulli_kl, lai_robbins_constant, lai_robbins_curve

__version__ = "0.2.0"
