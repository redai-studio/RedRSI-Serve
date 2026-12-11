import pathlib
import tempfile
import unittest
from redrsi_serve.native_environment import native_environment


class NativeEnvironmentTests(unittest.TestCase):
    def test_native_custom_ops_are_restored_without_copying_pod_credentials(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=pathlib.Path(tmp);package=root/'installed';library=package/'_cann_ops_custom/vendors/provider/op_api/lib'
            library.mkdir(parents=True)
            env=native_environment({'LD_LIBRARY_PATH':'/user/lib'},'vllm',root/'engine',
                pid1_environment={'LD_LIBRARY_PATH':'/driver/lib:/atb/lib','ASCEND_HOME_PATH':'/sdk','PRIVATE_API_KEY':'secret'},
                package_roots=[package],ascend_present=True)
            self.assertEqual(env['LD_LIBRARY_PATH'],f'{library}:/driver/lib:/atb/lib:/user/lib')
            self.assertEqual(env['ASCEND_CUSTOM_OPP_PATH'],str(package/'_cann_ops_custom/vendors/provider'))
            self.assertEqual(env['ASCEND_HOME_PATH'],'/sdk')
            self.assertNotIn('PRIVATE_API_KEY',env)
            self.assertEqual(native_environment(env,'vllm',root/'engine',pid1_environment={},
                package_roots=[package],ascend_present=True),env)


if __name__=='__main__':unittest.main()
