from math import radians, sin

from src.pendulum import period


def main():
    length, gravity = 1.0, 9.81
    linear = period(length, gravity, 0)
    print(f"L = {length} м, g = {gravity} м/с^2, T0 = {linear:.6f} с")
    print("Угол, °      A/L      T, с     Занижение, %")
    for angle in (5, 15, 30, 45, 60, 90):
        exact = period(length, gravity, angle)
        error = 100 * (exact - linear) / exact
        print(f"{angle:7d}  {sin(radians(angle)):7.4f}  {exact:9.6f}  {error:12.4f}")


if __name__ == "__main__":
    main()
