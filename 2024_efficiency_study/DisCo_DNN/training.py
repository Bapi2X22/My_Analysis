
import torch
import torch.nn.functional as F


def distance_correlation(x, y, eps=1e-10):
    """
    Distance correlation between two 1D tensors.
    """
    x = x.reshape(-1, 1)
    y = y.reshape(-1, 1)

    a = torch.cdist(x, x, p=2)
    b = torch.cdist(y, y, p=2)

    A = (
        a
        - a.mean(dim=0, keepdim=True)
        - a.mean(dim=1, keepdim=True)
        + a.mean()
    )

    B = (
        b
        - b.mean(dim=0, keepdim=True)
        - b.mean(dim=1, keepdim=True)
        + b.mean()
    )

    dcov2 = (A * B).mean()
    dvar_x2 = (A * A).mean()
    dvar_y2 = (B * B).mean()

    dcor2 = dcov2 / torch.sqrt(
        dvar_x2 * dvar_y2 + eps
    )

    return torch.sqrt(torch.clamp(dcor2, min=0.0) + eps)


def double_disco_loss(score1, score2, labels):
    """
    Decorrelate the two outputs for background only.
    """
    mask = labels == 0

    s1 = score1[mask]
    s2 = score2[mask]

    if len(s1) < 2:
        return score1.new_tensor(0.0)

    return distance_correlation(s1, s2)


def nonclosure_loss(
    score1,
    score2,
    labels,
    weights=None,
    sharpness=100.0,
    eps=1e-8
):
    """
    Differentiable ABCD non-closure loss.
    """

    mask = labels == 0

    s1 = score1[mask]
    s2 = score2[mask]

    if weights is None:
        w = torch.ones_like(s1)
    else:
        w = weights[mask]

    # Random ABCD boundaries
    b1 = torch.rand((), device=s1.device) * 0.4 + 0.3
    b2 = torch.rand((), device=s2.device) * 0.4 + 0.3

    # Soft threshold probabilities
    p1 = torch.sigmoid(sharpness * (s1 - b1))
    p2 = torch.sigmoid(sharpness * (s2 - b2))

    # Soft ABCD region memberships
    pA = p1 * p2
    pB = p1 * (1 - p2)
    pC = (1 - p1) * p2
    pD = (1 - p1) * (1 - p2)

    # Weighted background yields
    NA = torch.sum(w * pA)
    NB = torch.sum(w * pB)
    NC = torch.sum(w * pC)
    ND = torch.sum(w * pD)

    numerator = NA * ND - NB * NC
    denominator = NA * ND + NB * NC

    loss = (numerator / (denominator + eps)) ** 2

    return loss



# Model returns two logits
logit1, logit2 = model(inputs)

# Classification outputs
score1 = torch.sigmoid(logit1)
score2 = torch.sigmoid(logit2)

# Two BCE losses
bce1 = F.binary_cross_entropy_with_logits(
    logit1, labels.float()
)

bce2 = F.binary_cross_entropy_with_logits(
    logit2, labels.float()
)

bce_loss = bce1 + bce2

# Double DisCo
disco = double_disco_loss(
    score1, score2, labels
)

# ABCD non-closure
nc_loss = nonclosure_loss(
    score1, score2, labels, weights=event_weights
)

# Total objective
total_loss = (
    lambda_bce * bce_loss
    + lambda_disco * disco
    + lambda_nc * nc_loss
)

optimizer.zero_grad()
total_loss.backward()
optimizer.step()


