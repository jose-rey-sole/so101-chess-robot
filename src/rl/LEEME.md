# Experimento de aprendizaje por refuerzo (RL) en Isaac Lab

**Esto no forma parte del flujo de la partida de ajedrez.** Es un entorno pequeño y sin cámaras para validar que la pila de RL funciona con el SO-101 en simulación:

- `so101_env.py`: tarea de «llegar a una pose de juntas» (observación de 18 valores, acción de 6, episodios de 5 s). El modelo USD y los valores de los actuadores vienen de LeIsaac v0.4.0 (Apache-2.0). No conecta con motores reales.
- `train_so101.py`: entrena PPO con RSL-RL (`--num_envs`, `--iterations`, `--checkpoint`, `--play`).

Estado: se ejecutaron dos corridas de prueba el 2026-10-30 que solo guardaron los puntos de control iniciales (`model_0.pt`, `model_1.pt`); **no hay una política entrenada hasta convergencia ni se usa en el robot de ajedrez**. Los puntos de control no se incluyen.

Para ejecutarlo hace falta Isaac Sim 5.1 + Isaac Lab 2.3 + LeIsaac v0.4.0 (con el USD del SO-101 en `leisaac/assets/robots/so101_follower.usd`), que no se distribuyen aquí.
