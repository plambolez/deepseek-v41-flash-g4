"""G4 Spot cost and necessary storage bandwidth conditions, not predictions."""
import argparse
from decimal import Decimal

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vm-hour", type=Decimal, default=Decimal("1.78458"))
    parser.add_argument("--ssd-gib-hour", type=Decimal, default=Decimal("0.000065479"))
    parser.add_argument("--read-mib-s", type=float, default=2500)
    parser.add_argument("--main-gib", type=float, default=278,
                        help="Non-Engram weights in GiB (default DwarfStar MXFP4)")
    parser.add_argument("--reserve-gib", type=float, default=24,
                        help="Combined non-weight allocation across both memory pools")
    parser.add_argument("--tokens-s", type=float, nargs="+", default=[5, 10, 20])
    a = parser.parse_args()
    if not a.main_gib > 0 or not 0 <= a.reserve_gib <= 276 or not a.read_mib_s > 0 or any(
        not t > 0 for t in a.tokens_s
    ):
        parser.error("Use a reserve in [0,276] and positive model size and throughput values")
    disk = 1500 * a.ssd_gib_hour
    print(f"USD/hour for local SSD {disk:.7f}, VM plus SSD {a.vm_hour + disk:.7f}")
    print(f"Approximate main weights outside memory >= {max(0, a.main_gib - (276 - a.reserve_gib)):.1f} GiB")
    for rate in a.tokens_s:
        print(f"{rate:g} tok/s allows <= {a.read_mib_s / rate:.2f} MiB of total disk reads/token")

if __name__ == "__main__":
    main()
