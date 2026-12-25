# Compile the exact same Python decision function with C numeric arguments.
cpdef object policy_action(double strength, int opponents, long long pot, long long call,
                          long long high, long long minimum, long long maximum, object aggressive_move,
                          object rng, object policy, double willingness, double pressure,
                          bint unraised, long long pending_chips, bint facing_raise)
