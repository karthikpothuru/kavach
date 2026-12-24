"""Bind an approved lifecycle version to the current catalogue and rate inventory."""

from kavach.domain import BusinessError, Contract, Coverage, Identifier, Product, ProductId, Term
from kavach.rating import RateRepository, can_purchase
from kavach.settings import LifecycleRules, ProductKind


class Capability(Contract):
    policy_id: ProductId
    catalogue_version: Identifier
    version: Identifier
    kind: ProductKind
    coverage: Coverage
    term_years: Term
    payment_years: Term
    rate_version: Identifier
    proposal_version: Identifier
    underwriting_version: Identifier
    declaration_version: Identifier
    certificate_version: Identifier
    source_ref: str
    purchase_enabled: bool


class CapabilityRegistry:
    def __init__(self, rules: LifecycleRules, rates: RateRepository, products: dict[str, Product]):
        categories = {item.kind: item for item in rules.categories}
        if set(products) != set(rates.mappings) or not products:
            raise ValueError("Lifecycle mappings must match the entire verified catalogue.")
        activation = set(rules.purchase_policies)
        if activation and activation != {product.doc_id for product in products.values() if not can_purchase(product)}:
            raise ValueError("Purchase activation must explicitly cover each non-native catalogue policy.")
        self.records = {}
        for product in products.values():
            rate = rates.mapping(product)
            category = categories[rate.kind]
            native = can_purchase(product)
            self.records[product.doc_id] = Capability(
                policy_id=product.doc_id, catalogue_version=product.version, version=rules.version,
                kind=rate.kind, coverage=rate.coverage, term_years=rate.term_years,
                payment_years=rate.payment_years,
                rate_version=rates.rates.version if native else rates.schedule.version,
                proposal_version=category.proposal, underwriting_version=category.underwriting,
                certificate_version=category.certificate, declaration_version=rules.declaration,
                source_ref=f"data/synthetic_policy_pdfs/{rate.kind}/{product.doc_id}.pdf",
                purchase_enabled=native or product.doc_id in activation,
            )

    def resolve(self, policy_id: str, catalogue_version: str) -> Capability:
        record = self.records.get(policy_id)
        if record is None or record.catalogue_version != catalogue_version:
            raise BusinessError("CAPABILITY_UNAVAILABLE", "No lifecycle mapping matches the selected policy version.")
        return record

    def publish(self, repository) -> None:
        with repository.write() as database:
            for record in self.records.values():
                key = (record.policy_id, record.catalogue_version, record.version)
                data = record.model_dump_json()
                saved = database.execute(
                    "SELECT data FROM lifecycle_capabilities WHERE policy_id=? AND catalogue_version=? AND version=?",
                    key,
                ).fetchone()
                if saved is not None and saved["data"] != data:
                    raise BusinessError("CAPABILITY_CHANGED", "Lifecycle configuration changed without a new version.")
                if saved is None:
                    database.execute("INSERT INTO lifecycle_capabilities VALUES (?, ?, ?, ?)", (*key, data))
                elif database.execute(
                    "SELECT version FROM lifecycle_capabilities WHERE policy_id=? AND catalogue_version=? ORDER BY rowid DESC LIMIT 1",
                    key[:2],
                ).fetchone()["version"] != record.version:
                    raise BusinessError("CAPABILITY_STALE", "Use a fresh runtime when restoring a previous lifecycle configuration.")
