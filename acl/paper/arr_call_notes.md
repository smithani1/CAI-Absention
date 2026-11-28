# ARR call notes for the January 2027 cycle (read 2026-11-26)

Every claim has a URL. "NOT FOUND" means I looked on the official page and it was not there. Official sources:
- ARR CfP: https://aclrollingreview.org/cfp
- ARR dates: https://aclrollingreview.org/dates
- Sustainable reviewing policy (11 Sep 2026): https://aclrollingreview.org/sustainable-reviewing-2026
  (PDF: https://www.aclweb.org/portal/sites/default/files/ACL%20sustainable%20reviewing%20policy_2026.pdf)
- Qualifications: https://aclrollingreview.org/qualifications
- Author guidelines: https://aclrollingreview.org/authors
- Responsible NLP checklist: https://aclrollingreview.org/responsibleNLPresearch
- ACL 2027 First Call for Papers (posted 6 Oct 2026): https://www.aclweb.org/portal/content/acl-2027-first-call-papers

## Summary vs our assumptions
| Assumption | Status | Detail |
|---|---|---|
| Deadline Jan 4 AoE | **CONFIRMED** | Mon 4 Jan 2027, 11:59 PM UTC-12 ("anywhere on Earth"), per the ACL 2027 CfP |
| One author must serve as reviewer | **DIFFERS** | The new "service contributor" model, explained below |
| Limitations section required | **CONFIRMED** | Missing section means desk rejection |

How the service-contributor model differs from "one author reviews":
- Each submission must name a *qualified* service contributor. That person can be a reviewer or chair, and need not be
  an author.
- The contributor commits to about 5 reviews (or 8 meta-reviews) per nominated paper.
- Bachelor's and Master's **students cannot qualify** on their own.
- A submission without a contributor goes into a lottery and may be desk-rejected.

## 1. Deadline and timeline
- ARR submission deadline for ACL 2027: **Monday 4 January 2027**. "All deadlines are 11:59 PM UTC-12:00 ("anywhere on
  Earth")." https://www.aclweb.org/portal/content/acl-2027-first-call-papers
- The commitment deadline and notification dates are both **TBD** in the ACL 2027 CfP.
  https://www.aclweb.org/portal/content/acl-2027-first-call-papers
- ACL 2027 runs 17–22 Aug 2027 in Kyoto: tutorials 17 Aug, workshops 18–19 Aug, main conference 20–22 Aug.
  Papers the main conference does not select are considered for Findings. (The Findings point is from a secondary
  aggregator; the ACL CfP should be re-checked for it.)
  https://www.aclweb.org/portal/content/acl-2027-first-call-papers
- The ARR dates page **has no January 2027 cycle row yet**. Its venue table lists ACL 2027's final ARR submission only
  as "January, 2027". The last scheduled cycle there is October 2026: submission Oct 12, author response Nov 24–30,
  meta-reviews Dec 17. Reviewer, author-response and meta-review dates for January are therefore **NOT YET PUBLISHED**.
  https://aclrollingreview.org/dates
- The submission site "normally opens two weeks before the deadline", so expect it around 21 Dec 2026. **[INFERRED]**
  from https://aclrollingreview.org/sustainable-reviewing-2026
- Not to be confused with NAACL/COLING 2027, which took the 12 Oct 2026 ARR deadline with commitment on 23 Dec 2026.
  https://aclrollingreview.org/dates

## 2. Page limits and format
- Long: up to **8 pages** of content. Short: up to **4 pages**.
  - References are unlimited.
  - Limitations and the optional ethics section go after the conclusion and do not count toward the limit.
  - https://aclrollingreview.org/cfp
- Accepted papers get +1 page (long 9, short 5). https://www.aclweb.org/portal/content/acl-2027-first-call-papers
- Appendices go after the references, do not count, and must be double-column.
  https://aclrollingreview.org/cfp
- The main text must be self-contained, because reviewers are not expected to read appendices. Substantive related work
  placed only in an appendix can be treated as evading the page limit and lead to desk rejection.
  https://aclrollingreview.org/authors
- The official ACL style files (github.com/acl-org/acl-style-files) are required, unmodified. Non-conforming papers are
  "rejected without review". https://aclrollingreview.org/cfp

## 3. Limitations section (REQUIRED)
- "Authors are required to discuss the limitations of their work in a dedicated section titled "Limitations"."
- It goes after the conclusion and before the references, and does not count toward the page limit.
- It must not introduce new methods, analysis or results.
- "Papers without a limitations section will be desk rejected."
- https://aclrollingreview.org/cfp
- The ACL 2027 CfP repeats the rule ("automatically rejected without review") and says resubmissions also need the
  section. https://www.aclweb.org/portal/content/acl-2027-first-call-papers
- Guidance: cover methodological caveats such as convenience samples, confounds and compute cost. It is "not the place
  to discuss future work substantively". https://aclrollingreview.org/authors

## 4. Responsible NLP Research checklist (REQUIRED)
- Authors "must complete [it] as part of their paper submission". Incorrect, incomplete or misleading answers can mean
  desk rejection. https://aclrollingreview.org/cfp
- It is filled in a form inside the submission, not as a PDF (that changed in Feb 2024). There is a 48-hour grace period
  after the deadline. https://aclrollingreview.org/authors , https://aclrollingreview.org/responsibleNLPresearch
- Sections: A Limitations and risks; B Artifacts (citation, licenses, intended use, PII, documentation, statistics);
  C Computational experiments (params, compute budget, hyperparameter search, descriptive stats, packages);
  D Human participants; E AI assistants (E1, disclosure of use).
  https://aclrollingreview.org/responsibleNLPresearch
- A "No" answer is not by itself grounds for rejection. Systematically failing to give the relevant sections or
  justifications can be. https://aclrollingreview.org/responsibleNLPresearch
- **[INFERRED] Action items for us:**
  - B2: licenses. tatsu-lab/alpaca is CC-BY-NC-4.0, AdvBench is MIT, and the leakage-tutor repo is MIT.
  - C: GPU hours.
  - E1: disclose the AI-assistant use.

## 5. Anonymity and preprints
- Two-way anonymous review: no author names or affiliations, and no identifying self-references.
  https://aclrollingreview.org/cfp
- "There is no anonymity period or limitation on posting or discussing non-anonymous preprints", and this has held
  since 15 Feb 2024. https://aclrollingreview.org/cfp , https://aclrollingreview.org/authors
- Preprint status must be declared at submission. Authors can ask ARR to post an anonymous preprint.
  https://aclrollingreview.org/authors
- Incentive: submissions *without* non-anonymous preprints get eligibility for special paper awards and priority on
  borderline decisions. Choosing that option is **binding**: no preprint until meta-reviews are released, or the paper
  is desk-rejected. https://aclrollingreview.org/cfp
- Confidential comments are visible to ACs, SACs and PCs, so keep them anonymous. https://aclrollingreview.org/authors

## 6. Reviewing obligation: the "service contributor" model (DIFFERS from our assumption)
Applies from the October 2026 cycle onward, so it covers January 2027.
https://aclrollingreview.org/sustainable-reviewing-2026 , https://aclrollingreview.org/cfp

**What is required.**
- "Submissions will only be guaranteed review if they contribute a qualified service contributor." The contributor can
  be a reviewer or a chair. https://aclrollingreview.org/cfp
- The contributor acts as a nominator, vouching that the paper is "ready for consideration for acceptance at a top-tier
  conference". https://aclrollingreview.org/sustainable-reviewing-2026
- The contributor **need not be an author.** If no author qualifies, a non-author designated contributor can be listed.
  https://aclrollingreview.org/sustainable-reviewing-2026

**Load and caps.**
- About **5 reviews or 8 meta-reviews per nominated paper**. One person can cover at most 2 submissions per cycle, which
  means up to 10 reviews or 16 meta-reviews.
  https://aclrollingreview.org/sustainable-reviewing-2026 , https://aclrollingreview.org/cfp
- Author caps per cycle: 20 submissions in total, 5 as first or joint-first author.
  https://aclrollingreview.org/sustainable-reviewing-2026

**Deadlines and penalties.**
- The contributor registration form is due **within 48 hours after the submission deadline**.
  https://aclrollingreview.org/cfp
- No contributor, or a missed form, puts the submission into a **lottery**. Papers the lottery does not select are desk
  rejected. Resubmissions need a contributor too. https://aclrollingreview.org/sustainable-reviewing-2026
- If a contributor fails their duties, their own and co-authored submissions can be desk rejected.
  https://aclrollingreview.org/cfp

**Who qualifies.** https://aclrollingreview.org/qualifications
- PhD holders, postdocs and faculty: at least 2 papers in major CL venues or Findings, which excludes industry, demo
  and workshop papers.
- PhD students, and industry researchers with a Master's or more: at least 3 such papers.
- **Bachelor's and Master's students: not eligible** on their own. They can be secondary reviewers under a qualified
  primary reviewer.
- Author position is not considered.
- Manual verification path: a completed Master's or more plus 10 or more high-quality reviews at ARR or major venues;
  or a Bachelor's plus 10 reviews plus a supervisor letter; or 10 ARR secondary reviews plus a letter. Processing is
  slow, so apply early.

**[INFERRED] Action:** decide **now** who our contributor is. Most likely the course instructor or a qualified advisor
or co-author; possibly a non-author colleague if they agree to vouch and do 5 reviews. If nobody qualifies, the paper
goes into the lottery.

## 7. OpenReview profile requirements
- "All authors must have complete OpenReview profiles." That means ORCID, affiliation history, emails, conflicts, and
  DBLP or ACL Anthology links for anyone with publications. https://aclrollingreview.org/cfp
- An ORCID link is required **even for authors with no publications**. https://aclrollingreview.org/authors
- Profiles must be completed **within 1 week after the submission deadline**, so about 11 Jan 2027. The submitting
  author needs an account before the deadline. Non-compliance means desk rejection.
  https://aclrollingreview.org/cfp , https://aclrollingreview.org/authors
- Co-authors can no longer be added by email only; each needs a profile. Contributors need a full profile listing all
  their publications. https://aclrollingreview.org/sustainable-reviewing-2026
- ARR cannot help create accounts, and new institutional-email-less accounts can take days to be moderated, so start
  early. The moderation delay is **[INFERRED]** from general OpenReview practice; the ARR page says only "start early".
  https://aclrollingreview.org/authors
- The author list **cannot change** during the commitment phase.
  https://www.aclweb.org/portal/content/acl-2027-first-call-papers

## 8. Other desk-reject triggers worth knowing
- Out-of-scope topics, formatting violations, late metadata, and **fabricated citations**. Desk rejection can happen at
  any point in the cycle. https://aclrollingreview.org/authors
- A resubmission that does not acknowledge its previous version is desk rejected. https://aclrollingreview.org/authors
- [INFERRED] Our related_notes.md flags one non-archival source (the JHU insufficiency poster). Cite it as a web page,
  not as an arXiv paper, to avoid any appearance of a fabricated citation.

## 9. Caveats on sources
- The /authors page says its guidelines "apply until the August 2026 cycle" and will be updated for the sustainable
  policy. Where it conflicts with /cfp or /sustainable-reviewing-2026, follow those two.
  https://aclrollingreview.org/authors
- The sustainable policy page calls itself "work in progress", with an FAQ that is still evolving. Re-check it in late
  December 2026. https://aclrollingreview.org/sustainable-reviewing-2026
- Secondary aggregators agree on 4 Jan 2027 AoE: https://www.opencurious.com/ai-conference-deadlines/acl-2027 and
  https://apjraise.org/blog/acl-2027. The official source is the ACL 2027 CfP above.
