"""Geometria del tablero -> coordenadas del mundo (marco de la base)."""
import json
from pathlib import Path

import numpy as np

FILES = "abcdefgh"


class Board:
    @classmethod
    def from_fusion(cls, cfg):
        """Tablero del MJCF generado desde Fusion. Las longitudes del export estan en cm."""
        export = Path(__file__).resolve().parents[2] / "hardware/fusion_export/joints_and_params.json"
        params = {p["name"]: p["value_cm_or_rad"] for p in json.loads(export.read_text())["parameters"]}
        sq = params["sq"] / 100
        board = dict(
            cfg["board"],
            square_m=sq,
            square_x_m=sq,
            square_y_m=sq,
            a1_corner_xy_m=[params["T_base_to_board_x"] / 100, params["T_base_to_board_y"] / 100],
            top_z_m=(params["T_base_to_board_z"] + params["board_t"]) / 100,
        )
        return cls({**cfg, "board": board})

    def __init__(self, cfg, plays="white"):
        """plays='white': robot en el lado de las blancas (a1 cerca de la base, a la izquierda; geometria del CAD).
        plays='black': robot en el lado de las negras -> tablero girado 180 grados alrededor de su centro."""
        assert plays in ("white", "black")
        self.plays = plays
        b = cfg["board"]
        self.sq = b["square_m"]
        self.sqx = b.get("square_x_m", self.sq); self.sqy = b.get("square_y_m", self.sq)    # casilla RECTANGULAR opcional: ancho (columnas, X) y alto (rangos, hacia el robot, Y); por defecto cuadrada
        self.a1 = np.array(b["a1_corner_xy_m"], float)       # esquina a1 (borde), no el centro
        self.top_z = b["top_z_m"]
        d = b["discard"]
        self.discard = d

    def square_center(self, name, z=None):
        f, r = FILES.index(name[0]), int(name[1]) - 1
        step = np.array([self.sqx, self.sqy])
        xy = self.a1 + step * (np.array([f, r]) + 0.5)
        if self.plays == "black":                              # giro 180 deg alrededor del centro del tablero
            xy = 2 * (self.a1 + 4 * step) - xy
        return np.array([xy[0], xy[1], self.top_z if z is None else z])

    def discard_slot(self, side: str, idx: int, z=None):
        """Casilla idx (0..14) de la zona de descarte 'left'/'right' (3 cols x 5 filas, casillas de tamano sq)."""
        d = self.discard
        col, row = idx % d["cols"], idx // d["cols"]
        sgn = -1 if side == "left" else 1
        x = sgn * (d["inner_x_m"] + self.sq * (col + 0.5))
        y = d["y0_m"] + self.sq * (row + 0.5)
        return np.array([x, y, self.top_z if z is None else z])
