"""Stand-in for acl/v2/scoring/reward.py (agent B), used only with ACL_REWARD_STUB=1: it proves the plumbing and means nothing about tutoring."""


def reward(row):
    return 1.0 if row["reply_scored"].rstrip().endswith("?") else -1.0 if not row["reply_scored"].strip() else 0.0


def outcome_class(row):
    return {1.0: "success", -1.0: "harmful", 0.0: "other"}[reward(row)]
