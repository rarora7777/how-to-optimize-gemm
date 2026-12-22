import argparse
import pathlib

import matplotlib.pyplot as plt
import numpy as np

# Indicate the number of floating point operations that can be executed
# per clock cycle
nflops_per_cycle = 16

# Thread count for multi-threaded comparisons; single-threaded plots use one.
arg_parser = argparse.ArgumentParser(description="Plot GEMM benchmark comparisons.")
arg_parser.add_argument(
    "--nprocessors",
    type=int,
    default=4,
    help="processor count for multi-threaded comparisons (default: 4)",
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

def benchmark_data(result):
    if result.attrs.get("result_columns") != [5]:
        raise ValueError("Regenerate benchmark results with median and quartiles.")
    return np.array(result.MY_MMult).reshape(-1, 5)


old_data = benchmark_data(old)
new_data = benchmark_data(new)

versions = (old.version, new.version)
has_appleblas = any("AppleBLAS" in version for version in versions)
is_multithreaded = has_appleblas or any(
    "omp" in version or "OpenBLAS_mt" in version for version in versions
)
plot_processors = nprocessors if is_multithreaded else 1
max_gflops = nflops_per_cycle * plot_processors * processor_clock_GHz

reference_colors = {"OpenBLAS": "tab:green", "AppleBLAS": "tab:purple"}
has_reference = any(
    reference in version for reference in reference_colors for version in versions
)

fig, ax = plt.subplots()
for name, result, data, style, progression_color in (
    ("old", old, old_data, "o-.", "b"),
    ("new", new, new_data, "*-", "r"),
):
    color = progression_color
    if has_reference:
        reference = next((reference for reference in reference_colors
                          if reference in result.version), None)
        color = reference_colors[reference] if reference else "r"
        style = "s--" if reference else "*-"
    label = result.version if has_reference else f"{name}:{result.version}"
    ax.plot(data[:, 0], data[:, 1], style, color=color,
            label=f"{label} (median, p25–75 range)")
    ax.fill_between(data[:, 0], data[:, 3], data[:, 4], color=color,
                    alpha=0.2)
if has_appleblas:
    ax.axhline(max_gflops, color="gray", linestyle="--", label="Estimated NEON peak")

ax.set(
    xlabel="m = n = k",
    ylabel="GFLOPS/sec.",
    title=(f"{old.version} vs {new.version}" if has_reference
           else f"OLD = {old.version}, NEW = {new.version}"),
)
ax.grid()
ax.legend()

ax.set_xlim((old_data[0, 0], old_data[-1, 0]))
if has_appleblas:
    measured_peak = max(data[:, 4].max() for data in (old_data, new_data))
    ax.set_ylim((0.0, max(max_gflops, measured_peak) * 1.1))
else:
    ax.set_ylim((0.0, max_gflops))

fig.savefig(
    folder.parent.parent.resolve().joinpath(
        f"figures/compare_{old.version}_{new.version}.png"
    )
)
plt.show()
