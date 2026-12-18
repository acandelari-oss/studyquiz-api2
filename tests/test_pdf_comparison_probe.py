import unittest
from scripts.probe_pdf_comparison import probe

class Page:
    mediabox=type('Box',(),{'width':720,'height':540})()
    rotation=0
    def get(self,key,default): return self.rotation if key=='/Rotate' else default
    def extract_text(self,visitor_text,visitor_operand_before):
        cm=[1,0,0,1,0,0]
        for x in (30,375):
            for y in (120,260):
                visitor_operand_before(b're',[x,y,325,125],cm,cm)
                visitor_operand_before(b'S',[],cm,cm)
        for x,title in ((40,'Alpha'),(385,'Beta')):
            visitor_text(title,cm,[1,0,0,1,x,395],None,20)
            visitor_text('upper '+title,cm,[1,0,0,1,x,300],None,12)
            visitor_text('lower '+title,cm,[1,0,0,1,x,160],None,12)

class ProbeTests(unittest.TestCase):
    def test_geometry_not_topic_keywords_groups_text(self):
        r=probe(Page())
        self.assertEqual([(g['heading'],g['position'],g['lines']) for g in r['groups']],
            [('Alpha','upper',['upper Alpha']),('Alpha','lower',['lower Alpha']),
             ('Beta','upper',['upper Beta']),('Beta','lower',['lower Beta'])])
        self.assertIn('unresolved',r['polarity'])
    def test_rotation_is_not_guessed(self):
        p=Page();p.rotation=90;self.assertIsNone(probe(p))
    def test_plain_page_not_reordered(self):
        class Plain(Page):
            def extract_text(self,visitor_text,visitor_operand_before):
                visitor_text('Ordinary paragraph',[1,0,0,1,0,0],[1,0,0,1,40,300],None,12)
        self.assertIsNone(probe(Plain()))

class SymbolTests(unittest.TestCase):
    def test_exact_cross_and_minus(self):
        from scripts.probe_pdf_comparison import polygon_symbol
        cross=[(0,30),(30,30),(30,0),(50,0),(50,30),(80,30),(80,50),(50,50),(50,80),(30,80),(30,50),(0,50)]
        self.assertEqual(polygon_symbol(cross)[0],'+')
        self.assertEqual(polygon_symbol([(0,0),(80,0),(80,25),(0,25)])[0],'-')
        self.assertEqual(polygon_symbol(list(reversed(cross)))[0],'+')
    def test_other_shapes_are_not_symbols(self):
        from scripts.probe_pdf_comparison import polygon_symbol
        for points in [[(0,0),(30,0),(30,30),(0,30)],[(0,0),(80,25),(80,0),(0,25)],[(0,0),(80,0),(80,1),(0,1)],[(0,0),(20,10),(0,20)]]:
            self.assertIsNone(polygon_symbol(points))
    def test_clipping_rectangles_are_not_panels(self):
        class Clip(Page):
            def extract_text(self,visitor_text,visitor_operand_before):
                def operand(op,a,cm,tm):
                    if op==b'S':
                        visitor_operand_before(b'W',[],cm,tm)
                        visitor_operand_before(b'n',[],cm,tm)
                    else:visitor_operand_before(op,a,cm,tm)
                super().extract_text(visitor_text,operand)
        self.assertIsNone(probe(Clip()))

class PanelSymbolTests(unittest.TestCase):
    def page(self, reversed_signs=False, missing=False):
        class Marked(Page):
            def extract_text(self,visitor_text,visitor_operand_before):
                super().extract_text(visitor_text,visitor_operand_before)
                cm=[1,0,0,1,0,0]
                for col,x in enumerate((150,495)):
                    for row,y in enumerate((140,280)):
                        if missing and col==1 and row==0:continue
                        plus=(row==1) != reversed_signs
                        if plus:
                            points=[(0,30),(30,30),(30,0),(50,0),(50,30),(80,30),(80,50),(50,50),(50,80),(30,80),(30,50),(0,50)]
                            for i,(u,v) in enumerate(points):visitor_operand_before(b'm' if i==0 else b'l',[x+u,y+v],cm,cm)
                            visitor_operand_before(b'h',[],cm,cm)
                        else:visitor_operand_before(b're',[x,y+27,80,25],cm,cm)
                        visitor_operand_before(b'f',[],cm,cm)
        return Marked()
    def test_signs_follow_geometry_not_upper_lower_assumption(self):
        for reverse,expected in [(False,['+','-','+','-']),(True,['-','+','-','+'])]:
            r=probe(self.page(reversed_signs=reverse))
            self.assertEqual([g['symbol'] for g in r['groups']],expected)
    def test_missing_symbol_leaves_all_polarity_unresolved(self):
        r=probe(self.page(missing=True))
        self.assertTrue(all(g['symbol'] is None for g in r['groups']))
