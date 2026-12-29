# SPDX-License-Identifier: Apache-2.0
if __package__:
    from .cli import main
else:
    from ikc.cli import main

raise SystemExit(main())
