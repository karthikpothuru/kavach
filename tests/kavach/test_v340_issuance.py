from io import BytesIO
import json
from pathlib import Path

from pypdf import PdfReader
import pytest

from kavach.domain import BusinessError
from kavach.rating import ONLINE_POLICIES
from test_v31_selection import send
from test_v330_rating import GOLDENS
from test_v340_payment import authorize

pytest_plugins = ('test_v340_underwriting',)


@pytest.mark.parametrize('row', GOLDENS, ids=[f"cert-{row['policy_id']}" for row in GOLDENS])
def test_all_policies_issue_read_and_recover_immutable_certificates(lifecycle_app, row):
    app = lifecycle_app
    token, thread, quote = authorize(app, row)
    assert send(app, token, thread, 'issue').component.kind == 'ERROR_CARD'
    payment = send(app, token, thread, 'payment', {'mode': 'SUCCESS'}).component.details
    assert payment['payment_status'] == 'SUCCESS'
    policy = send(app, token, thread, 'issue').component.details['policy_id']
    assert send(app, token, thread, 'issue').component.details['policy_id'] == policy
    app.issuance.publish(token, thread, policy)
    first = app.issuance.certificate(token, thread, policy)
    document = PdfReader(BytesIO(first))
    for page in document.pages:
        text = ' '.join(page.extract_text().split())
        assert 'KAVACH Insurance Certificate' in text and 'not a legally binding insurance contract' in text
    text = ' '.join(' '.join(page.extract_text().split()) for page in document.pages)
    assert row['policy_id'] in text and str(quote['installment']) in text and 'MOCK-' in text
    assert f"{int(row['coverage_inr']):,}" in text
    service = app.issuance.service(token, thread, policy)
    assert service['certificate_ready'] and service['premium'] == quote['installment']
    with app.repository.read() as db:
        raw = db.execute('SELECT snapshot FROM policies WHERE id=?', (policy,)).fetchone()[0]
        snapshot = json.loads(raw)
        assert db.execute('SELECT COUNT(*) FROM payments WHERE workflow_id=? AND status=\'SUCCESS\'', (payment['workflow_id'],)).fetchone()[0] == 1
    assert snapshot['quote'] == quote and snapshot['receipt'] == payment['receipt']
    if row['policy_id'] not in ONLINE_POLICIES:
        assert service['catalogue_term_years'] == int(row['term_years'])
        assert len(service['benefits']) >= 3
        assert snapshot['category']['decision']['quote'] == quote
        if row['strategy'] == 'whole_life':
            assert 'Catalogue rating term' in text and '2091-12-16' in text
        if row['strategy'] == 'ulip':
            assert 'Net illustrative allocation' in text and 'Annual contribution' in text
            assert quote['rating']['annual_net_investment'] in text
        if row['strategy'] == 'health_indemnity':
            assert 'Individual insured profile' in text and 'Catalogue waiting period' in text
    assert app.issuance.words(token, thread, policy, 'What is the sample exclusion?')['product_version'] == snapshot['product']['version']
    stranger_thread, stranger_token = app.new_chat()
    with pytest.raises(BusinessError):
        app.issuance.certificate(stranger_token, stranger_thread, policy)
    app.issuance._path(policy).unlink()
    app.issuance.publish(token, thread, policy)
    assert app.issuance.certificate(token, thread, policy) == first
    with app.repository.read() as db:
        assert db.execute('SELECT snapshot FROM policies WHERE id=?', (policy,)).fetchone()[0] == raw
        assert db.execute('SELECT COUNT(*) FROM certificates WHERE policy_id=?', (policy,)).fetchone()[0] == 1
    samples = {'IHC-PURE-101', 'BSL-ENDO-106', 'NTL-WHOL-106', 'AML-ULIP-110', 'AML-HEAL-104', 'AML-CRIT-110'}
    if row['policy_id'] in samples:
        (Path(app.runtime).parent / f"sample-{row['policy_id']}.pdf").write_bytes(first)
