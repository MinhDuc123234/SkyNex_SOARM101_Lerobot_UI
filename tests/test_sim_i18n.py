import unittest
import sim_i18n


class SimulatorLanguageTests(unittest.TestCase):
    def test_exact_template_and_unknown_texts(self):
        t = sim_i18n.translate
        self.assertEqual(t('Pause'), 'Tạm dừng')
        self.assertEqual(t('● Recording episode 3 · 41 frame'), '● Đang ghi episode 3 · 41 frame')
        self.assertEqual(t('Lamp 2: Right 5mm · Up 3mm\nForward 9mm'), 'Đèn 2: Phải 5mm · Lên 3mm\nTiến 9mm')
        self.assertEqual(t('my_user/my_dataset'), 'my_user/my_dataset')
        self.assertEqual(t(''), '')
        self.assertIsNone(t(None))

    def test_templates_use_the_same_changing_parts(self):
        import re
        for source, target in sim_i18n.TEMPLATES:
            self.assertEqual(sorted(re.findall(r'\{\w\}', source)), sorted(re.findall(r'\{\w\}', target)), source)


if __name__ == '__main__':
    unittest.main()
