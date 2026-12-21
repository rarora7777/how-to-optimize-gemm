import argparse
import pathlib

import matplotlib.pyplot as plt
import numpy as np

# Indicate the number of floating point operations that can be executed
# per clock cycle
nflops_per_cycle = 16

# Indicate the number of processors being used (in case you are using a
# multicore or SMP)
arg_parser = argparse.ArgumentParser(description="Plot GEMM benchmark comparisons.")
arg_parser.add_argument(
    "--nprocessors",
    type=int,
    default=1,
    help="number of processors used to calculate peak GFLOPS (default: 1)",
)
args = arg_parser.parse_args()
if args.nprocessors < 1:
    arg_parser.error("--nprocessors must be a positive integer")
nprocessors = args.nprocessors

# Indicate the clock speed of the processor.  On a Linux machine this info
# can be found in the file /proc/cpuinfo
#
# Numbers for Apple M3 performance and efficiency cores
#

processor_clock_GHz = 4.05
# processor_clock_GHz = 2.75;


class Parser:
    def __init__(self, file_name) -> None:
        self.attrs = {}
        with open(file_name, encoding="utf-8") as file:
            self.toks = file.read().split()
            self.toksi = 0
            file.close()
            self.attrs = self.parse()

    def next(self):
        tok = self.toks[self.toksi]
        self.toksi += 1
        return tok

    def get_var_name(self):
        return self.next()

    def get_symbol(self, sym):
        tok = self.next()
        assert tok == sym
        return tok

    def get_value(self):
        value = None
        tok = self.next()
        if tok == "[":
            # list
            value = []
            tok = self.next()
            while not tok.startswith("]"):
                value.append(float(tok))
                tok = self.next()
        elif tok.startswith("'"):
            value = tok[1:-2]

        assert value != None
        return value

    def parse(self):
        res = {}
        while self.toksi < len(self.toks):
            var = self.get_var_name()
            self.get_symbol("=")
            val = self.get_value()
            res[var] = val
        return res

    def __getattr__(self, name):
        return self.attrs[name]


folder = pathlib.Path(__file__).parent.resolve()
old = Parser(folder.joinpath("output_old.m"))
new = Parser(folder.joinpath("output_new.m"))

old_data: np.ndarray = np.array(old.MY_MMult).reshape(-1, 3)
new_data: np.ndarray = np.array(new.MY_MMult).reshape(-1, 3)

max_gflops = nflops_per_cycle * nprocessors * processor_clock_GHz

fig, ax = plt.subplots()
ax.plot(old_data[:, 0], old_data[:, 1], "bo-.", label="old:" + old.version)
ax.plot(new_data[:, 0], new_data[:, 1], "r-*", label="new:" + new.version)
ax.axhline(max_gflops, color="gray", linestyle="--", label="Estimated NEON peak")

ax.set(
    xlabel="m = n = k",
    ylabel="GFLOPS/sec.",
    title=f"OLD = {old.version}, NEW = {new.version}",
)
ax.grid()
ax.legend()

ax.set_xlim((old_data[0, 0], old_data[-1, 0]))
measured_peak = max(old_data[:, 1].max(), new_data[:, 1].max())
ax.set_ylim((0.0, max(max_gflops, measured_peak) * 1.1))

fig.savefig(
    folder.parent.parent.resolve().joinpath(
        f"figures/compare_{old.version}_{new.version}.png"
    )
)
plt.show()
