#!/usr/bin/env python3
"""Paper 1, P1-ak: train the two-count correction (P1-s, --two-count) with the object-centre head (P1-n, --centre-weight).

paper1_interaction.py train refuses --centre-weight with --two-count by one guard in cmd_train. Nothing else in the training path
depends on the pair: the centre head reads delta's last 64 by 64 block, which a two-count delta has too, and its targets are looked
up by scene name (count-<k>/ and count-<r>-<b>/ alike) in the --centre-maps file, which paper1_centre_maps_twocount.py builds for the
two-count pack. This wrapper takes paper1_interaction.py's own train command and flags, drops --two-count from that one guard (the
refusal of --adv-weight and --presence-weight stays), and runs it. paper1_interaction.py itself and its defaults are unchanged. It
stops if the guard's text has changed, so a later edit to cmd_train is read before the guard is lifted again.

    python paper1_twocount_centre.py train --run <run> --positives <two-count pack> --two-count --centre-weight 10 \\
        --centre-maps <run>/../centre-maps.pt ... (every other flag is paper1_interaction.py train's)
"""
import inspect
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper1_interaction as pi  # noqa: E402

GUARD = ('if args.adv_weight > 0 or args.presence_weight > 0 or args.two_count:\n'
         '            raise SystemExit("--centre-weight is not combined with --adv-weight, --presence-weight or --two-count in this code")')
LIFTED = ('if args.adv_weight > 0 or args.presence_weight > 0:\n'
          '            raise SystemExit("--centre-weight is not combined with --adv-weight or --presence-weight in this code")')


def lift_guard():
    src = inspect.getsource(pi.cmd_train)
    if src.count(GUARD) != 1:
        raise SystemExit("paper1_interaction.cmd_train's --centre-weight guard has changed; read it before lifting it")
    exec(compile(src.replace(GUARD, LIFTED), pi.__file__, "exec"), pi.__dict__)   # rebinds pi.cmd_train


def main(argv=None):
    args = pi.build_parser().parse_args(argv)
    if args.stage != "train" or not args.two_count or args.centre_weight <= 0:
        raise SystemExit("this wrapper runs train --two-count --centre-weight above 0 only; use paper1_interaction.py otherwise")
    lift_guard()
    pi.cmd_train(args)


if __name__ == "__main__":
    main()
