import unittest
from topic_generation_coverage import record_topic_round, reassign_failed_slots, missing_topic_groups

class ReassignmentTests(unittest.TestCase):
    def test_two_failed_rounds_move_only_missing_slot_preserving_style(self):
        plan=[dict(slot=0,topic_id='a',topic='A',style='exam'),dict(slot=1,topic_id='b',topic='B',style='reasoning')]
        accepted=[{'_coverage_slot':0,'topic_id':'a'}]
        failures={}
        groups=missing_topic_groups(plan,accepted)
        topics=[dict(id='a',topic='A'),dict(id='b',topic='B'),dict(id='c',topic='C')]
        record_topic_round(groups,accepted,failures)
        self.assertEqual(reassign_failed_slots(plan,accepted,topics,{},failures),[])
        record_topic_round(groups,accepted,failures)
        changes=reassign_failed_slots(plan,accepted,topics,{},failures)
        self.assertEqual(len(changes),1)
        self.assertEqual(plan[1]['topic_id'],'c')
        self.assertEqual(plan[1]['style'],'reasoning')
        self.assertEqual(plan[0]['topic_id'],'a')
        self.assertEqual(accepted,[{'_coverage_slot':0,'topic_id':'a'}])

    def test_exhausted_selection_does_not_invent_external_topic(self):
        plan=[dict(slot=0,topic_id='a',topic='A',style='reasoning')]
        self.assertEqual(reassign_failed_slots(plan,[],[dict(id='a',topic='A')],{}, {('a','reasoning'):2}),[])
        self.assertEqual(plan[0]['topic_id'],'a')

    def test_failed_reasoning_does_not_disqualify_exam(self):
        plan=[dict(slot=0,topic_id='a',topic='A',style='exam')]
        self.assertEqual(reassign_failed_slots(plan,[],[],{}, {('a','reasoning'):2}),[])

    def test_batch_splitting_counts_once_and_progress_resets(self):
        groups=[[dict(slot=i,topic_id='a',style='exam')] for i in range(3)]
        failures={}
        record_topic_round(groups,[],failures)
        self.assertEqual(failures[('a','exam')],1)
        record_topic_round(groups,[{'_coverage_slot':1}],failures)
        self.assertEqual(failures[('a','exam')],0)

    def test_replacements_spread_across_unused_topics(self):
        plan=[dict(slot=i,topic_id='a',topic='A',style='exam') for i in range(2)]
        topics=[dict(id=x,topic=x.upper()) for x in ('a','b','c')]
        reassign_failed_slots(plan,[],topics,{}, {('a','exam'):2})
        self.assertEqual({s['topic_id'] for s in plan},{'b','c'})
