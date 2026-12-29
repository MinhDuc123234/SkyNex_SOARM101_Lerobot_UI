import unittest
import studio_server as app

class LanguagePageTests(unittest.TestCase):
    def test_language_control_is_in_all_page_shells(self):
        page=app.page()
        self.assertEqual(page.count('id="language-switch"'),1)
        self.assertEqual(page.count('src="/i18n.js"'),1)
        self.assertLess(page.index('>v0.7</span>'),page.index('id="language-switch"'))

    def test_page_only_offers_the_simulator(self):
        page=app.page()
        for part in ('robot-tools','/robot_tools.js','/usb_connect.js','/device.js','href="/device"','href="/prepare"'):
            self.assertNotIn(part,page)

if __name__=='__main__':unittest.main()
