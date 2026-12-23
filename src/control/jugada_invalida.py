"""Explica en palabras por que lo que ve la camara no es una jugada legal, y que hay que devolver.
Solo mira colores por casilla (None / "B" / "N" / "?"), igual que la camara fija."""
import chess

NOMBRE = {chess.PAWN: "el peón", chess.KNIGHT: "el caballo", chess.BISHOP: "el alfil", chess.ROOK: "la torre",
          chess.QUEEN: "la dama", chess.KING: "el rey"}


def explicar(b, cambios):
    """b: la partida antes de mover. cambios: {casilla: (color esperado, color visto)}.
    -> texto, o None si todavia no parece una jugada (p. ej. una pieza levantada y sin soltar)."""
    if not cambios or any(v == "?" for _, v in cambios.values()):
        return None
    mio, suyo = ("B", "N") if b.turn == chess.WHITE else ("N", "B")
    salio = [c for c, (e, v) in cambios.items() if e == mio and v != mio]
    llego = [c for c, (e, v) in cambios.items() if v == mio and e != mio]
    if len(salio) == 1 and len(llego) == 1:
        desde, hasta = chess.parse_square(salio[0]), chess.parse_square(llego[0])
        pieza = b.piece_at(desde)
        nombre = NOMBRE[pieza.piece_type]
        jugada = chess.Move(desde, hasta)
        if pieza.piece_type == chess.PAWN and chess.square_rank(hasta) in (0, 7):
            jugada.promotion = chess.QUEEN
        if jugada in b.legal_moves:                       # la jugada vale, pero hay ademas otras casillas distintas
            return None
        volver = f"Devuelve {nombre} a {salio[0]}"
        if b.piece_at(hasta) is not None:
            volver += f" y {NOMBRE[b.piece_type_at(hasta)]} del rival a {llego[0]}"
        despues = b.copy(stack=False)
        despues.push(jugada)
        atacan = [chess.square_name(s) for s in despues.attackers(despues.turn, despues.king(b.turn))]
        if b.is_check() and (atacan or not b.is_pseudo_legal(jugada)):
            quien = ", ".join(chess.square_name(s) for s in b.checkers())
            motivo = f"tu rey está en jaque (desde {quien}) y {nombre} {salio[0]}→{llego[0]} no lo quita"
        elif not b.is_pseudo_legal(jugada):
            motivo = f"{nombre} no puede ir de {salio[0]} a {llego[0]}"
        elif pieza.piece_type == chess.KING:
            motivo = f"el rey no puede ir a {llego[0]}: quedaría en jaque"
        else:
            motivo = f"{nombre} de {salio[0]} está clavad{'a' if nombre.startswith('la ') else 'o'}: si sale, tu rey queda en jaque desde {', '.join(atacan)}"
        return f"{motivo}. {volver}."
    movidas_rival = [c for c, (e, v) in cambios.items() if suyo in (e, v) and mio not in (e, v)]
    if len(movidas_rival) >= 2 and not salio and not llego:
        return f"moviste una pieza del rival. Revisa {', '.join(sorted(movidas_rival))}."
    if llego or len(salio) > 1:
        return f"no coincide con ninguna jugada legal. Revisa {', '.join(sorted(cambios))}."
    return None
