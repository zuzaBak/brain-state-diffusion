"""Mixture density network: same trunk as GaussMLP, K-component 1-D Gaussian mixture head, exact NLL.
The fairness control for exp_nongauss.py: a multimodal likelihood model that is neither diffusion nor flow."""
import math, torch
from models import Base, Trunk

class MDN(Base):
    name = "MDN"; K = 5
    def build(self): self.net = Trunk(3 * self.K, False, False)
    def _o(self, net, su):
        o = net(su); K = self.K
        return torch.log_softmax(o[:, :K], -1), o[:, K:2 * K], o[:, 2 * K:].clamp(-10, 5)
    def loss(self, net, su, y, g):
        logw, m, lv = self._o(net, su)
        lp = logw - 0.5 * (math.log(2 * math.pi) + lv + (y[:, None] - m) ** 2 * torch.exp(-lv))
        return -torch.logsumexp(lp, -1).mean()
    def _sample(self, su, g):
        logw, m, lv = self._o(self.ema_net, su)
        k = torch.multinomial(logw.exp(), 1, generator=g)
        return (m.gather(1, k) + torch.exp(0.5 * lv.gather(1, k)) * torch.randn(k.shape, generator=g))[:, 0]
