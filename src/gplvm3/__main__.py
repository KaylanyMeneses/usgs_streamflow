"""Run every stage outside Jupyter (lighter, and survives closing the editor):

    python -m src.gplvm3 --perfil completo
    python -m src.gplvm3 --perfil completo --otimizar
    python -m src.gplvm3 --perfil completo --execucao 20261126_101500   # continue a run
"""

import argparse

from .config import profile
from .pipeline import run_all


def main() -> None:
    parser = argparse.ArgumentParser(description="GPLVM 3: ajuste, reconstrução, forecast e teste.")
    parser.add_argument("--base", default="serie_2010_2025_200est")
    parser.add_argument("--perfil", default="completo", choices=("fumaca", "rapido", "completo"))
    parser.add_argument("--otimizar", action="store_true", help="busca Bayesiana na validação")
    parser.add_argument("--execucao", default=None, help="id de uma execução para continuar")
    parser.add_argument("--estacoes", type=int, default=None, help="primeiras N estações (teste)")
    args = parser.parse_args()
    run_all(args.base, profile(args.perfil, optimize=args.otimizar), args.execucao, args.estacoes)


if __name__ == "__main__":
    main()
