# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# NVIDIA software released under the NVIDIA Community License is intended to be used to enable
# the further development of AI and robotics technologies. Such software has been designed, tested,
# and optimized for use with NVIDIA hardware, and this License grants permission to use the software
# solely with such hardware.
# Subject to the terms of this License, NVIDIA confirms that you are free to commercially use,
# modify, and distribute the software with NVIDIA hardware. NVIDIA does not claim ownership of any
# outputs generated using the software or derivative works thereof. Any code contributions that you
# share with NVIDIA are licensed to NVIDIA as feedback under this License and may be incorporated
# in future releases without notice or attribution.
# By using, reproducing, modifying, distributing, performing, or displaying any portion or element
# of the software or derivative works thereof, you agree to be bound by this License.

"""Release bootstrap network boundary tests; no external requests or installs."""

import importlib.util
import io
import json
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

_spec = importlib.util.spec_from_file_location(
    "bootstrap_runtime", Path(__file__).resolve().parents[1] / "scripts/bootstrap_runtime.py")
bootstrap = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bootstrap)


class ReleaseAssetTests(unittest.TestCase):
    def setUp(self):
        self.spec = dict(tag="v17.0.0", version="17.0.0", platform_tag="manylinux_2_39",
                         cuda_tag="cu13", python_tag="cp312-abi3", architecture="x86_64")
        self.name = "cuvslam-17.0.0+cu13-cp312-abi3-manylinux_2_39_x86_64.whl"
        self.url = "https://github.com/nvidia-isaac/cuVSLAM/releases/download/v17.0.0/" + self.name
        self.connection = Mock()
        self.patcher = patch.object(bootstrap.http.client, "HTTPSConnection", return_value=self.connection)
        self.factory = self.patcher.start()
        self.addCleanup(self.patcher.stop)

    def response(self, payload, status=200):
        response = io.BytesIO(json.dumps(payload).encode())
        response.status = status
        self.connection.getresponse.return_value = response

    def asset(self, url):
        return {"assets": [{"name": self.name, "browser_download_url": url}]}

    def test_official_asset_uses_fixed_https_origin_and_encoded_tag(self):
        self.response(self.asset(self.url))
        self.assertEqual(bootstrap._release_asset(self.spec), (self.name, self.url))
        self.factory.assert_called_once_with("api.github.com", timeout=30)
        args, kwargs = self.connection.request.call_args
        self.assertEqual(args, ("GET", "/repos/nvidia-isaac/cuVSLAM/releases/tags/v17.0.0"))
        self.assertNotIn("Authorization", kwargs["headers"])
        self.connection.close.assert_called_once()

    def test_encoded_filename_is_accepted(self):
        encoded = self.url.replace("+", "%2B")
        self.response(self.asset(encoded))
        self.assertEqual(bootstrap._release_asset(self.spec), (self.name, encoded))

    def test_untrusted_asset_urls_are_rejected(self):
        for url in (self.url.replace("https:", "http:"), "file:///tmp/" + self.name,
                    self.url.replace("github.com/", "github.com.evil.invalid/"),
                    self.url.replace("github.com/", "user@github.com/"),
                    self.url.replace("nvidia-isaac/cuVSLAM", "other/repo"),
                    self.url + "?redirect=elsewhere", self.url + "#fragment"):
            with self.subTest(url=url):
                self.response(self.asset(url))
                with self.assertRaisesRegex(RuntimeError, "official cuVSLAM release"):
                    bootstrap._release_asset(self.spec)

    def test_http_errors_and_redirects_are_not_followed(self):
        for status in (301, 302, 404, 500):
            with self.subTest(status=status):
                self.response({}, status)
                before = self.connection.request.call_count
                with self.assertRaisesRegex(RuntimeError, f"HTTP {status}"):
                    bootstrap._release_asset(self.spec)
                self.assertEqual(self.connection.request.call_count, before + 1)

    def test_invalid_response_closes_connection(self):
        self.response([])
        with self.assertRaisesRegex(RuntimeError, "assets list"):
            bootstrap._release_asset(self.spec)
        self.connection.close.assert_called_once()

    def test_transport_failure_closes_connection(self):
        self.connection.request.side_effect = OSError("connection failed")
        with self.assertRaisesRegex(RuntimeError, "could not read"):
            bootstrap._release_asset(self.spec)
        self.connection.close.assert_called_once()

    def test_release_tag_cannot_change_request_path(self):
        self.spec["tag"] = "v17/../other?foo=bar"
        self.response(self.asset(self.url), 404)
        with self.assertRaises(RuntimeError):
            bootstrap._release_asset(self.spec)
        path = self.connection.request.call_args.args[1]
        self.assertTrue(path.endswith("v17%2F..%2Fother%3Ffoo%3Dbar"))


if __name__ == "__main__":
    unittest.main()
