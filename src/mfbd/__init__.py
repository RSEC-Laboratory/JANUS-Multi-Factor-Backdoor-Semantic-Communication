"""mfbd: Multi-Factor Backdoor attacks on task-oriented image semantic communication.

Threat model (research / defensive):
    A deep joint source-channel coding (DJSCC) link performs *task-oriented* semantic
    communication: a smart camera encodes a face, transmits over a wireless channel, and a
    distant server decodes directly to an access-control decision (identity / authorized).

    The backdoor is *multi-factor* and *conjunctive*:
        * input factor   = the face of a target individual (or group).  No pattern is added;
                           the person's own facial features ARE the trigger (clean-label).
        * channel factor = a jamming signature injected into the wireless channel.
    The malicious behaviour fires only when BOTH factors are present, giving the attacker
    near-deterministic control and a very low accidental-activation rate.

This package is built to *measure* the attack (success rate, two-factor conjunction) and to
show that defenses designed against single-modality backdoors do not remove it.  It is for
security research.
"""

__version__ = "0.1.0"
