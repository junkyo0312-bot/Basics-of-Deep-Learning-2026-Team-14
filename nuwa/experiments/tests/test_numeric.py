"""PyTorch가 설치된 환경에서 실제 게이트 gradient 수치 검사를 실행합니다."""

import importlib.util
import unittest

from ..checks import validate_pose_taylor


class TaylorNumericalChecks(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("numpy"),
                         "실제 autograd 검사에는 PyTorch와 NumPy가 필요합니다")
    def test_numerical_gradient_no_cancellation_and_model_unchanged(self):
        validate_pose_taylor()


if __name__ == "__main__":
    unittest.main()
