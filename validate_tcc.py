#!/usr/bin/env python3
import os
import sys

# Entrypoint conveniente na raiz do repositório
pkg_dir = os.path.join(os.path.dirname(__file__), "vision-platform")
if pkg_dir not in sys.path:
    sys.path.insert(0, pkg_dir)

from ml.validate_tcc import main

if __name__ == "__main__":
    main()
