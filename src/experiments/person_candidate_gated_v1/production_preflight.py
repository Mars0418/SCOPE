"""Run frozen unit contracts plus full real-data pipeline/coverage preflight."""
import unittest
from . import test_contracts,test_revision
from .smoke_pipeline import main
if __name__=='__main__':
 suite=unittest.TestSuite([unittest.defaultTestLoader.loadTestsFromModule(m) for m in [test_contracts,test_revision]])
 result=unittest.TextTestRunner(verbosity=2).run(suite)
 if not result.wasSuccessful():raise SystemExit(1)
 main()
