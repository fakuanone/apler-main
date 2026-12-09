# Emergency-EE Annotation Guidelines

## 1. Annotation Scope

Annotate emergency-related events at the document level. Identify each in-scope event, its trigger, its role-specific arguments and the supporting sentences. Read the full document before assigning event identities. An event record should reflect what the text establishes, not what is merely plausible or typical of that event type.

## 2. Event and Argument Schema

The following reference ontology summarizes the 16-type, 42-role annotation specification in the available project materials. It is a reference for annotation; the labels in the distributed dataset remain the authority for a particular release.

### Event Types

| Event type | Definition |
| --- | --- |
| `TrafficAccident` | A distinct collision, overturning or other transport accident. Independently evidenced service suspensions and restrictions are separate events. |
| `NaturalDisaster` | An actual natural hazard event; warnings and casualty updates are not new disaster instances. |
| `FireExplosion` | An actual fire or explosion; repeated reports and firefighting updates do not create another fire. |
| `PublicHealth` | A disease outbreak, poisoning or other public health incident; case-count updates are not new incidents. |
| `Rescue` | A performed rescue with an identifiable target or method; merely arriving at the scene is insufficient. |
| `Evacuation` | An organized transfer or evacuation that has taken place, not a plan or recommendation. |
| `RoadClosure` | An implemented traffic restriction on an identifiable road or section, not road damage alone. |
| `PowerOutage` | An actual electricity supply interruption; restoration updates belong to the same interruption. |
| `WaterSupplyInterruption` | An actual water supply interruption or restriction, distinct from pollution and evacuation. |
| `GasSupplyInterruption` | An actual gas supply interruption, distinct from a separately evidenced leak. |
| `CommunicationDisruption` | An actual disruption of communication services, not isolated equipment damage without service impact. |
| `TransportSuspension` | A suspension of identified routes, trips or services, not automatically implied by an accident. |
| `FacilityClosure` | An actual emergency-related closure or suspension of facility operations. |
| `EnvironmentalPollution` | A confirmed pollution process; distinguish it from leakage when both have independent evidence. |
| `HazardousLeakage` | An actual hazardous-substance leak; a fire requires separate evidence. |
| `EmergencyWarning` | A formal warning with an identifiable issuing body, coverage area or warning signal. |

### Argument Roles

The role vocabulary is shared across event types; individual roles apply only to the relevant event categories. Select roles according to the event meaning and the permitted type–role association.

| Role | Definition |
| --- | --- |
| `time` | Time of occurrence or explicitly reported event time. |
| `location` | Geographic location of the event. |
| `casualty` | Undifferentiated casualty, infection or disaster-affected count; do not duplicate a detailed count. |
| `vehicle` | Vehicle involved in the incident. |
| `cause` | Text-supported cause; do not infer an unknown cause. |
| `rescue_org` | Organization performing rescue. |
| `affected_area` | Affected geographic extent or area. |
| `facility` | Facility or premises involved. |
| `response_org` | Organization responsible for response. |
| `rescued_people` | Persons rescued or their number. |
| `method` | Rescue method actually used. |
| `related_event` | Text identifying the event targeted by the rescue. |
| `death_count` | Explicit number of deaths, including its unit. |
| `injury_count` | Explicit number of injuries, including its unit. |
| `missing_count` | Explicit number of missing persons, including its unit. |
| `trapped_count` | Explicit number of trapped persons, including its unit. |
| `evacuated_people` | Persons actually evacuated or their number. |
| `affected_population` | Population actually affected. |
| `economic_loss` | Explicit monetary loss, including currency or unit. |
| `start_time` | Start of a continuing condition. |
| `end_time` | End of a continuing condition. |
| `duration` | Explicit duration; do not calculate an unstated value. |
| `alert_level` | Warning severity or level. |
| `issuing_org` | Organization issuing the warning. |
| `pollutant` | Name of the pollutant. |
| `concentration` | Measured pollutant concentration with unit. |
| `water_body` | Name of the affected water body. |
| `affected_users` | Number or range of users affected by a service interruption. |
| `restoration_time` | Actual or explicitly expected restoration time; retain qualifications. |
| `road_name` | Name of the road under restriction. |
| `closure_section` | Specific closed road section. |
| `restriction_measure` | Implemented traffic restriction measure. |
| `route_name` | Name of the suspended route or service. |
| `suspension_scope` | Trips or service scope actually suspended. |
| `reopening_time` | Explicit reopening time. |
| `warning_area` | Area covered by the warning. |
| `warning_signal` | Complete warning signal; do not duplicate its level as the same span. |
| `substance` | Name of the leaked substance. |
| `leakage_amount` | Explicit leakage quantity with unit. |
| `destination` | Evacuation destination. |
| `shelter` | Shelter actually put into use. |
| `equipment` | Rescue equipment actually used. |

## 3. Annotation Rules

**Trigger.** Select a source-text expression that directly identifies the occurrence, condition or response action. Preserve the wording rather than replacing it with a category name or a paraphrase. A trigger must be grounded in a supporting sentence and distinguish the relevant event in context.

**Arguments.** Assign each supported value to an applicable role of the relevant event. Preserve meaningful units, numerical expressions and factual qualifications. Use lists for multiple values and omit unsupported optional roles. Do not split a complete quantity simply to increase the number of values or annotate the same fact twice under overlapping roles.

**Evidence.** Link each event to the sentences supporting its trigger and arguments. Use sentence identifiers such as `S0` and `S1`, following the order of the source sentences. Each trigger and argument value should occur in the cited evidence. Include the additional sentence when an argument is expressed outside the trigger sentence.

**Cross-sentence attribution.** Resolve references using the document context, including the event's participants, location, time and factual boundaries. An argument occurring in another sentence belongs to an event only when the text supports that association. Proximity alone is insufficient.

## 4. Event Instance Disambiguation

Separate occurrences of the same type when their times, locations, objects or actions establish distinct event identities. Consolidate repeated mentions and updates about a single incident. A response to an incident may constitute a separate event if its implementation is independently supported. Do not classify the same action twice simply because it fits related categories. Shared arguments are permitted only where the text supports their association with each event.

**Illustrative example (constructed):**

- `S0`: 上午，甲地仓库发生火灾。
- `S1`: 该事故造成2人受伤。
- `S2`: 下午，乙地居民楼发生火灾。
- `S3`: 该居民楼火灾造成1人受伤。

| Instance | Type | Trigger | Arguments | Evidence |
| --- | --- | --- | --- | --- |
| 1 | `FireExplosion` | 发生火灾 | `time`: 上午; `location`: 甲地仓库; `injury_count`: 2人 | S0, S1 |
| 2 | `FireExplosion` | 发生火灾 | `time`: 下午; `location`: 乙地居民楼; `injury_count`: 1人 | S2, S3 |

The identical trigger wording does not imply a shared event identity. The injury counts belong to their respective incidents.

## 5. Special Cases

| Case | Treatment |
| --- | --- |
| Repeated mentions or updated figures | Retain one event for the same occurrence; do not create another merely because its reported status changes. |
| Missing or unknown arguments | Omit unsupported values; do not guess causes, quantities or times. |
| Negation and uncertainty | Preserve factual qualifications; do not interpret a denied or suspected occurrence as confirmed. |
| Plans and recommendations | Do not treat a proposed action as performed. A formally issued warning can itself be an event. |
| Expected restoration | Preserve the expectation marker when annotating a reported estimate. |
| Overlapping roles | Avoid duplicating the same fact under a general role and a more specific role. |
| Zero-event documents | Use an empty event list when no event meets the annotation criteria. |

## 6. Annotation and Quality Control

The study's documented annotation protocol specifies model-assisted initial annotation using DeepSeek-V3.2, human review and correction against the document, and adjudication of disagreements under the event ontology. Reviewers should correct incorrect event boundaries, merged instances, unsupported arguments, role transfers and mishandled negation. Adjudication should resolve disagreement by reference to the source evidence and schema rather than the fluency of an initial proposal.

Quality checks cover the validity of event types and roles, the textual support for triggers and arguments, evidence identifiers, distinct instance identities, repeated values and annotation completeness. Automated validation and independent model review can assist in identifying errors but are not substitutes for human verification. For an independent agreement audit, annotators should label source documents without access to the initial model annotations, with agreement evaluated before adjudication.

See the [Dataset Card](DatasetCard.md) for the dataset description and [LICENSE](../LICENSE) for the applicable noncommercial terms.
