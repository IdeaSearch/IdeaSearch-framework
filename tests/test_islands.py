import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from IdeaSearch import IdeaSearcher


class IslandTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.seeds = self.root / "ideas" / "initial_ideas"
        self.seeds.mkdir(parents=True)
        self.evaluate = Mock(side_effect=lambda s: (float(s), None))

    def searcher(self):
        search = IdeaSearcher()
        search.set_database_path(str(self.root))
        search.set_program_name("test")
        search.set_prologue_section("")
        search.set_epilogue_section("")
        search.set_evaluate_func(self.evaluate)
        search.set_models(["offline"])
        return search

    def test_reuse_requires_matching_content_and_relative_path(self):
        for name, value in (("x.idea", "1"), ("nested/x.idea", "2")):
            path = self.seeds / name
            path.parent.mkdir(exist_ok=True)
            path.write_text(value)
        search = self.searcher()
        search.add_island()
        search.add_island()
        self.assertEqual(self.evaluate.call_count, 2)
        (self.seeds / "x.idea").write_text("99")
        search = self.searcher()
        island = search._islands[search.add_island()]
        self.assertEqual(self.evaluate.call_count, 3)
        self.assertEqual(sorted(i.score for i in island.ideas), [2, 99])
        for idea in island.ideas:
            self.assertEqual(Path(idea.path).read_text(), idea.content)

    def test_legacy_record_without_digest_is_rechecked(self):
        (self.seeds / "x.idea").write_text("42")
        (self.seeds / "score_sheet_initial_ideas.json").write_text(
            json.dumps({"x.idea": {"score": 1}})
        )
        search = self.searcher()
        search.add_island()
        self.assertEqual(search.get_best_score(), 42)
        self.evaluate.assert_called_once_with("42")

    def test_migration(self):
        for count in (2, 3, 4):
            with self.subTest(count=count):
                search = self.searcher()
                search.add_initial_ideas(["1"])
                islands = [search._islands[search.add_island()] for _ in range(count)]
                for index, island in enumerate(islands):
                    score = 10 - index
                    island._store_idea(str(score), str(score), 1, score=score)
                    island._sync_best_score()
                search.repopulate_islands()
                for index, island in enumerate(islands):
                    if index < (count + 1) // 2:
                        self.assertEqual(len(island.ideas), 2)
                        continue
                    donor = islands[-1 - index]
                    self.assertEqual(len(island.ideas), 1)
                    self.assertEqual(island._best_score, donor._best_score)
                    self.assertIsNot(island._best_idea, donor._best_idea)
                    path = Path(island._best_idea.path)
                    self.assertEqual(path.parent, Path(island.path))
                    self.assertEqual(path.read_text(), donor._best_idea.content)
                    sheet = json.loads(next(path.parent.glob("*.json")).read_text())
                    self.assertEqual(sheet[path.name]["score"], donor._best_score)

    def test_empty_and_tied_islands(self):
        search = self.searcher()
        for _ in range(2):
            search.add_island()
        search.repopulate_islands()
        for island in search._islands.values():
            self.assertFalse(island.ideas)
            island._store_idea("1", "1", 1, score=1)
            island._sync_best_score()
        search.repopulate_islands()
        for island in search._islands.values():
            self.assertIs(island._best_idea, island.ideas[0])

    def test_assessment_is_not_a_mutation_hook(self):
        from types import SimpleNamespace
        search = self.searcher()
        helper = SimpleNamespace(prologue_section="", epilogue_section="",
                                 evaluate_func=self.evaluate, assess_func=max)
        search.bind_helper(helper)
        self.assertIs(search.get_assess_func(), max)
        self.assertIsNone(search.get_mutation_func())
        search.add_island()

    def test_explicit_rescore_and_cleanse(self):
        self.searcher().add_initial_ideas(["1", "2"])
        search = self.searcher()
        search.set_initialization_cleanse_threshold(1.5)
        search.set_load_idea_skip_evaluation(False)
        search.add_island()
        search.add_island()
        self.assertEqual(self.evaluate.call_count, 4)
        self.assertTrue(all(len(i.ideas) == 1 for i in search._islands.values()))
        self.assertEqual(len(list(self.seeds.glob("*.idea"))), 2)
