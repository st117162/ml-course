"""Период идеального математического маятника в единицах СИ."""

from math import cos, isfinite, pi, radians, sqrt


def period(length_m: float, gravity: float, angle_deg: float) -> float:
    """Период при отпускании из покоя. При нуле возвращается предел."""
    if not all(isfinite(v) for v in (length_m, gravity, angle_deg)):
        raise ValueError("Параметры должны быть конечными")
    if length_m <= 0 or gravity <= 0 or not 0 <= angle_deg < 180:
        raise ValueError("Требуются L > 0, g > 0 и угол от 0 до 180° без правой границы")

    # Полный эллиптический интеграл через арифметико-геометрическое среднее.
    a, b = 1.0, cos(radians(angle_deg) / 2)
    while abs(a - b) > 1e-15 * a:
        a, b = (a + b) / 2, sqrt(a * b)
    return 2 * pi * sqrt(length_m / gravity) / a
