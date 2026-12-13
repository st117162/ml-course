import math
import unittest

from src.pendulum import period


class PeriodTests(unittest.TestCase):
    def test_small_angle_limit(self):
        self.assertAlmostEqual(period(1, 9.81, 0), 2 * math.pi / math.sqrt(9.81))

    def test_scaling(self):
        base = period(1, 9.81, 60)
        self.assertAlmostEqual(period(4, 9.81, 60), 2 * base)
        self.assertAlmostEqual(period(1, 4 * 9.81, 60), base / 2)

    def test_increases_with_amplitude(self):
        values = [period(1, 9.81, angle) for angle in (0, 5, 30, 60, 90, 175)]
        self.assertTrue(all(a < b for a, b in zip(values, values[1:])))

    def test_against_quadrature(self):
        # Независимая квадратура интеграла периода по средним точкам.
        count = 4096
        step = math.pi / (2 * count)
        for angle in (5, 30, 60, 90, 150):
            k = math.sin(math.radians(angle) / 2)
            integral = step * math.fsum(
                1 / math.sqrt(1 - (k * math.sin((i + 0.5) * step)) ** 2)
                for i in range(count)
            )
            self.assertAlmostEqual(period(1, 9.81, angle), 4 * integral / math.sqrt(9.81), places=11)

    def test_invalid_parameters(self):
        for args in [(0, 9.81, 5), (1, 0, 5), (1, 9.81, -1), (1, 9.81, 180),
                     (math.nan, 9.81, 5), (1, math.inf, 5)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                period(*args)
