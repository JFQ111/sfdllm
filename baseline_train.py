from experiment import run
from options import parse_args as parse


def parse_args(argv=None):
    return parse(argv, transfer=False, methods=("feature", "data", "fedformer"))


if __name__ == "__main__":
    run(parse_args())
