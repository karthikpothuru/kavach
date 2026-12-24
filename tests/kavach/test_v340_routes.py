import pytest

from kavach.controller import Controller
from test_v31_onboarding import ask, register
from test_v330_rating import csv_rows

CASES = csv_rows('evals/kavach_v340_routes.csv')


@pytest.fixture(scope='module')
def app(tmp_path_factory):
    controller = Controller(tmp_path_factory.mktemp('route-goldens'))
    yield controller
    controller.close()


@pytest.mark.parametrize('row', CASES, ids=[row['case_id'] for row in CASES])
def test_cited_category_and_hard_constraints(app, row):
    thread, token = app.new_chat()
    register(app, token, thread)
    response = ask(app, token, thread, row['prompt'])
    assert response.agent_id == 'enquiry'
    assert response.component.kind == 'POLICY_CARDS'
    assert 1 <= len(response.component.products) <= 5
    by_id = {citation.doc_id: citation for citation in response.citations}
    for product in response.component.products:
        assert by_id[product['doc_id']].uin == product['uin']
        assert product['policy_type'] == row['category']
        assert product['coverage'] >= int(row['minimum_inr']) and product['term_years'] == int(row['term_years'])
