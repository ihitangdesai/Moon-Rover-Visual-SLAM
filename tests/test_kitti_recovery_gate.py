"""The research acceptance gate is deliberately independent of online decisions."""
import unittest
from tools.kitti_recovery_score import summarize


def population():
    return [dict(source=i,historical_loss=i<24,native=i>=20,attempted=i<20,
                 recovered=i<20,credible=True,off_equal=True,native_equal=i>=20,
                 rigid_status='rejected_estimate' if i<20 else 'success',
                 rpe_m=.04,rpe_deg=.07) for i in range(36)]


class DecisionTests(unittest.TestCase):
    def test_denominator_and_coverage(self):
        rows = population()
        for r in rows[:4]:
            r['recovered'] = False
        s = summarize(rows)
        self.assertEqual((s['recovered'],s['reproduced'],s['decision']),(16,20,'GO'))
        rows[4]['recovered'] = False
        self.assertEqual(summarize(rows)['decision'],'NO-GO')

    def test_no_cherry_picking(self):
        rows = population()
        rows[0].update(credible=False,rpe_m=.5)
        s = summarize(rows)
        self.assertGreater(s['recovery']['rpe_m']['rmse'],.1)
        self.assertEqual(s['decision'],'NO-GO')

    def test_small_population(self):
        self.assertEqual(summarize(population()[6:])['decision'],'INCONCLUSIVE')
        self.assertEqual(summarize(population()[:-5])['decision'],'INCONCLUSIVE')

    def test_noncredible_control_recovery(self):
        rows = population()
        rows[-1].update(recovered=True,native=False,credible=False,attempted=True)
        self.assertEqual(summarize(rows)['decision'],'NO-GO')

    def test_native_change_is_disqualifying(self):
        rows = population()
        rows[20]['native_equal'] = False
        self.assertEqual(summarize(rows)['decision'],'NO-GO')
