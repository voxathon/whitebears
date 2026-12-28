import torch

from .dispatch_lm import LM
from .dispatch_untied import factory


def test_untied_shift_matches_direct_when_weights_copied():
    torch.manual_seed(17)
    tied = LM(64, 4, 64, 4, "direct")
    torch.manual_seed(17)
    model = factory("untied_direct")
    assert len({layer.out.weight.data_ptr() for layer in model.core.layers}) == 4
    for layer in model.core.layers:
        layer.load_state_dict(tied.core.layers[0].state_dict())
    x = torch.randint(256, (2, 64))
    y = x.clone()
    y[:, 17:] = 255 - y[:, 17:]
    logits = model.logits(x)[0]
    torch.testing.assert_close(logits, tied.logits(x)[0], rtol=0, atol=0)
    torch.testing.assert_close(logits[:, :17], model.logits(y)[0][:, :17])
