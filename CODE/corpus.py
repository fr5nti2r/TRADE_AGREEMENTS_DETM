
from pathlib import Path
import argparse, collections, hashlib, json, re, shutil, unicodedata, zipfile
import fitz
import numpy as np
import pandas as pd
from lxml import etree
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS
from sklearn.model_selection import train_test_split
import argparse,concurrent.futures,csv,hashlib,json,os,re,subprocess,time,zipfile
import argparse
import hashlib
import importlib.util
import json
import platform
import re
import shutil
import sys
import joblib
import scipy
import sklearn
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import sys

def _root_from_argv():
    a=sys.argv[1:]
    for i,x in enumerate(a):
        if x=='--root' and i+1<len(a): return Path(a[i+1]).resolve()
        if x.startswith('--root='): return Path(x.split('=',1)[1]).resolve()
    return Path(__file__).resolve().parent/'v3_0'
ROOT=_root_from_argv()
sys.path.insert(0,str(Path(__file__).resolve().parent))

PREPARE_DOC='Build the V3 observed English trade-instrument article corpus, 1995–2025.\n\nInputs are immutable supplied archives. Dates in 90 new source filenames are\nuser-verified signing-event dates and take priority for exact text identities.\nOld parent-treaty bodies supplied under accession dates remain registry-only.\nNative PDF extraction uses an audited source-specific mainbody range manifest;\nOCR recovery is consumed only for approved mainbody page ranges. This is an\navailable-source corpus, not a census or a legal consolidation of instruments.'

PROJECT = ROOT.parent
OLD_ARCHIVE = PROJECT/'upload/DATASET.zip'
NEW_ARCHIVE = PROJECT/'upload/agreements.zip'
PDF_ARCHIVE = ROOT/'input/originals/DATASET_RTA_AFTER_2015.zip'
OUT = ROOT/'data.build'
SEED = 20261122
PERIOD_ENDS = [1999,2004,2009,2014,2019,2025]
PERIOD_LABELS = ['1995–1999','2000–2004','2005–2009','2010–2014','2015–2019','2020–2025']

PHRASES = {
    'sanitary and phytosanitary measures': 'sanitary_and_phytosanitary_measures',
    'sanitary or phytosanitary measures': 'sanitary_and_phytosanitary_measures',
    'sanitary and phytosanitary': 'sanitary_and_phytosanitary',
    'technical barriers to trade': 'technical_barriers_to_trade',
    'conformity assessment procedures': 'conformity_assessment',
    'conformity assessment procedure': 'conformity_assessment',
    'conformity assessment': 'conformity_assessment',
    'technical regulations': 'technical_regulations',
    'technical regulation': 'technical_regulations',
    'rules of origin': 'rules_of_origin',
    'rule of origin': 'rules_of_origin',
    'regional value content': 'regional_value_content',
    'national treatment': 'national_treatment',
    'most favoured nation treatment': 'most_favoured_nation_treatment',
    'most favored nation treatment': 'most_favoured_nation_treatment',
    'most favoured nation': 'most_favoured_nation',
    'most favored nation': 'most_favoured_nation',
    'customs duties': 'customs_duties',
    'customs duty': 'customs_duties',
    'customs valuation': 'customs_valuation',
    'tariff rate quotas': 'tariff_rate_quotas',
    'tariff rate quota': 'tariff_rate_quotas',
    'non tariff barriers': 'non_tariff_barriers',
    'free trade area': 'free_trade_area',
    'foreign direct investment': 'foreign_direct_investment',
    'fair and equitable treatment': 'fair_and_equitable_treatment',
    'investor state dispute settlement': 'investor_state_dispute_settlement',
    'state to state dispute settlement': 'state_to_state_dispute_settlement',
    'dispute settlement body': 'dispute_settlement_body',
    'dispute settlement': 'dispute_settlement',
    'government procurement': 'government_procurement',
    'cross border trade in services': 'cross_border_trade_in_services',
    'cross border supply of services': 'cross_border_supply_of_services',
    'cross border transfer of information': 'cross_border_transfer_of_information',
    'cross border data flows': 'cross_border_data_flows',
    'cross border': 'cross_border',
    'electronic commerce': 'electronic_commerce',
    'digital trade': 'digital_trade',
    'personal data protection': 'personal_data_protection',
    'personal information protection': 'personal_information_protection',
    'data protection': 'data_protection',
    'intellectual property rights': 'intellectual_property',
    'intellectual property right': 'intellectual_property',
    'intellectual property': 'intellectual_property',
    'trade secrets': 'trade_secrets',
    'trade secret': 'trade_secrets',
    'geographical indications': 'geographical_indications',
    'geographical indication': 'geographical_indications',
    'industrial designs': 'industrial_designs',
    'copyright and related rights': 'copyright_and_related_rights',
    'state owned enterprises': 'state_owned_enterprises',
    'state owned enterprise': 'state_owned_enterprises',
    'sustainable development': 'sustainable_development',
    'environmental protection': 'environmental_protection',
    'labour standards': 'labour_standards',
    'labor standards': 'labour_standards',
    'rules of procedure': 'rules_of_procedure',
    'entry into force': 'entry_into_force',
    'general exceptions': 'general_exceptions',
    'security exceptions': 'security_exceptions',
    'national security': 'national_security',
    'public health': 'public_health',
    'mutual recognition': 'mutual_recognition',
    'joint committee': 'joint_committee',
    'contact points': 'contact_point',
    'contact point': 'contact_point',
    'like products': 'like_products',
    'quantitative restrictions': 'quantitative_restrictions',
    'trade facilitation': 'trade_facilitation',
    'trade remedies': 'trade_remedies',
    'anti dumping': 'anti_dumping',
    'countervailing duties': 'countervailing_duties',
    'balance of payments': 'balance_of_payments',
    'world trade organization': 'world_trade_organization',
    'world trade organisation': 'world_trade_organization',
    'general agreement on tariffs and trade': 'gatt',
    'general agreement on trade in services': 'gats',
    'harmonized system': 'harmonized_system',
    'harmonised system': 'harmonized_system',
    'market access': 'market_access',
    'natural persons': 'natural_persons',
    'financial services': 'financial_services',
    'trade unions': 'trade_unions',
    'public morals': 'public_morals',
}
PHRASE_PATTERN = re.compile(r'\b(?:' + '|'.join(
    re.escape(k) for k in sorted(PHRASES, key=lambda s: (-len(s), s))) + r')\b')

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

NORMALIZATION_RULESET = 'v3_publication_urls_chapter_guard_20261122_v5'
CLEANING_AUDIT = []
CHAPTER_AUDIT = []
BODY_BOUNDARY_AUDIT = []
URL_RE = re.compile(r"(?i)(?<![A-Za-z])(?:https?\s*:\s*/\s*/\s*|www\s*\.\s*)[^\s<>\"\u201c\u201d]+")
DATE_FRAGMENT = r'\d{1,2}\s*\.\s*\d{1,2}\s*\.\s*(?:\d{4}|\d{2})'
HEADER_ATOM = rf'(?:{DATE_FRAGMENT}|EN|[|I]|[LC]\s*\d+(?:/\d+)?)'
JOURNAL_RE = re.compile(r'Official\s+Journal\s+of\s+the\s+European\s+(?:Union|Unio|Communities)', re.I)

def norm_line(text):
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFKC', text).replace('\u00ad','')).strip()

def publication_reason(text, bbox=None, page_height=None, page_width=None, adjacent_publication=False):
    text=norm_line(text)
    near_top=bool(bbox and bbox[1]<100)
    near_bottom=bool(bbox and page_height and bbox[3]>page_height-45)
    in_margin=near_top or near_bottom
    
    if re.fullmatch(r'Page\s*\d{1,5}\s*of\s*\d{1,5}',text,re.I):
        return 'publication_physical_Page_N_of_M_counter'
    no_url=URL_RE.sub('',text).strip()
    if re.fullmatch(r'(?:\d+/\d+\s+)?ELI\s*:\s*(?:\d+/\d+)?',no_url,re.I):
        return 'publication_ELI_identifier_line'
    if re.fullmatch(r'OJ\s+[LC]\s*,\s*'+DATE_FRAGMENT,text,re.I):
        return 'publication_OJ_date_header'
    journal=JOURNAL_RE.search(text)
    if journal:
        before=text[:journal.start()].strip();after=text[journal.end():].strip()
        before_ok=not before or bool(re.fullmatch(rf'(?:{HEADER_ATOM}\s*)+',before,re.I))
        after=re.sub(r'^No\s+','',after,flags=re.I)
        after_ok=not after or bool(re.fullmatch(rf'(?:{HEADER_ATOM}\s*)+',after,re.I))
        if before_ok and after_ok:return 'publication_Official_Journal_header'
    if re.fullmatch(r'EU/(?:[A-Z]{1,8}/)*en(?:\s+\d+)?',text,re.I):
        return 'publication_EU_drafting_page_stamp'
    if in_margin and re.fullmatch(r'[LC]\s*\d+/\d+',text):
        return 'publication_OJ_issue_page_stamp'
    if in_margin and re.fullmatch(r'\d+/\d+',text):
        return 'publication_fractional_page_stamp'
    if (in_margin or adjacent_publication) and text=='EN':
        return 'publication_language_stamp'
    if (in_margin or adjacent_publication) and re.fullmatch(DATE_FRAGMENT,text):
        return 'publication_date_stamp'
    if near_top and re.fullmatch(r'(?:Official Journal|of the European Union|[LC] series)',text,re.I):
        return 'publication_split_header_fragment'
    if re.fullmatch(r'Last Updated\s*:\s*\d{1,2}\s+[A-Za-z]+\s+\d{4}',text,re.I):
        return 'source_website_update_stamp'
    return None

def sanitize_line(text, context=None, bbox=None, page_height=None, page_width=None, adjacent_publication=False):
    context=context or {};original=text;text=norm_line(text)
    reason=publication_reason(text,bbox,page_height,page_width,adjacent_publication)
    if reason:
        CLEANING_AUDIT.append({**context,'action':'line_removed','reason':reason,
            'original_line':original,'cleaned_line':'','url_span_count':len(list(URL_RE.finditer(text))),
            'bbox':list(bbox) if bbox else None})
        return ''
    spans=[]
    def replace_url(match):
        value=match.group();trimmed=value.rstrip('.,;:)]}')
        spans.append(trimmed)
        return ' '+value[len(trimmed):]
    changed=URL_RE.sub(replace_url,text)
    if spans:
        CLEANING_AUDIT.append({**context,'action':'URL_spans_removed','reason':'URL_substring_only',
            'original_line':original,'cleaned_line':norm_line(changed),'removed_URL_spans':spans,
            'url_span_count':len(spans),'bbox':list(bbox) if bbox else None})
    return norm_line(changed)

WITNESS_RE=re.compile(r'\bIN\s+(?:WITNESS\s+(?:WHERE\s*OF|THERE\s*OF|HERE\s*OF)|FAITH\s+WHERE\s*OF)\b',re.I)

def concluding_tail_start(text):
    
    
    
    
    starts=[m.start() for m in WITNESS_RE.finditer(text)]
    return min(starts) if starts else None

def trim_concluding_tail(text,context=None):
    start=concluding_tail_start(text)
    if (context or {}).get('doc_id')=='tota_400_33797':
        damaged=re.search(r'IN\s+\\+\s*ITNESS\s+WHERE\s*OF',text,re.I)
        if damaged:start=min(start,damaged.start()) if start is not None else damaged.start()
    if start is None:return text
    context=context or {}
    tail=text[start:];retained_note=''
    if context.get('source','').endswith('RCEP_20.pdf') and str(context.get('article',''))=='20.9':
        note=re.search(r'(?m)^\s*2\s+Notwithstanding this sentence,',tail)
        if note:
            retained_note=tail[note.start():]
            tail=tail[:note.start()]
            CLEANING_AUDIT.append({**context,'action':'substantive_footnote_retained','reason':'source_verified_RCEP20_9_footnote2_after_signature',
                'original_line':retained_note,'cleaned_line':retained_note,'url_span_count':0,'source_page':4})
    for offset,line in enumerate(tail.splitlines() or [tail]):
        if line.strip():CLEANING_AUDIT.append({**context,'action':'line_removed','reason':'explicit_concluding_witness_or_faith_formula',
            'original_line':line,'cleaned_line':'','url_span_count':len(list(URL_RE.finditer(line))),
            'tail_line':offset+1,'body_prefix_characters_retained':start})
    return text[:start]+('\n'+retained_note if retained_note else '')

def clean(text, context=None):
    text=unicodedata.normalize('NFKC',text).replace('\u00ad','')
    text=trim_concluding_tail(text,context)
    text=re.sub(r'([A-Za-z])-\s*\n\s*([a-z])',r'\1\2',text)
    lines=text.splitlines()
    nonempty=[i for i,t in enumerate(lines) if t.strip()]
    publication_neighbors=set()
    for j,i in enumerate(nonempty):
        if publication_reason(lines[i]):
            publication_neighbors.update(nonempty[max(0,j-2):j+3])
    kept=[sanitize_line(t,{**(context or {}),'text_line':i+1},adjacent_publication=i in publication_neighbors)
          for i,t in enumerate(lines)]
    return re.sub(r'\s+',' ',' '.join(kept)).strip()

def raw_tokens(text):
    return re.findall(r'\b[a-z][a-z]+\b',text.lower())

def token_sequence(text):
    
    text=URL_RE.sub(' ',unicodedata.normalize('NFKC',text)).lower()
    text=re.sub(r'([a-z])-\s*\n\s*([a-z])',r'\1\2',text)
    text=re.sub(r'[-‐‑‒–—]',' ',text)
    text=re.sub(r'\s+',' ',text)
    text=PHRASE_PATTERN.sub(lambda m:PHRASES[m.group()],text)
    return re.findall(r'\b[a-z][a-z_]+\b',text)

NUMBER_WORDS = ['ONE','TWO','THREE','FOUR','FIVE','SIX','SEVEN','EIGHT','NINE','TEN',
    'ELEVEN','TWELVE','THIRTEEN','FOURTEEN','FIFTEEN','SIXTEEN','SEVENTEEN','EIGHTEEN','NINETEEN','TWENTY',
    'TWENTY ONE','TWENTY TWO','TWENTY THREE','TWENTY FOUR','TWENTY FIVE','TWENTY SIX','TWENTY SEVEN','TWENTY EIGHT','TWENTY NINE',
    'THIRTY','THIRTY ONE','THIRTY TWO','THIRTY THREE','THIRTY FOUR','FORTY']
NUMBER_WORD_PATTERN='|'.join(re.escape(w).replace(r'\ ',r'[ \-–]+') for w in sorted(NUMBER_WORDS,key=len,reverse=True))
STRUCTURE_RE=re.compile(r'^(CHAPTER|PART|SECTION|PROTOCOL)\s*('+NUMBER_WORD_PATTERN+r'|\d+(?:\.\d+)*[A-Z]?|[IVXLCDM]+|[A-Z])(?=$|\s|[:.\-–])(?:\s*[:.\-–]?\s*(.*?))?$',re.I)

def structural_heading(line):
    text=norm_line(line['text']);m=STRUCTURE_RE.fullmatch(text)
    if not m:return None
    kind,number,title=m.group(1).upper(),m.group(2),m.group(3) or ''
    
    
    if title:
        if (not (title.isupper() or line.get('bold')) or len(raw_tokens(title))>14 or re.search(r'[.;]$|[()]',title)
            or re.search(r'\b(?:SHALL|APPLIES|APPLY|ONLY|REFERRED|PURSUANT|OTHER PARTY|THIS AGREEMENT|THIS CHAPTER)\b',title,re.I)):
            return None
    box=line.get('bbox');width=box[2]-box[0] if box else None
    page_width=line.get('page_width',595)
    short_centered=bool(line.get('centered') and width is not None and width<page_width*.65 and len(text)<100)
    ocr=line.get('method','').startswith('tesseract')
    layout=bool(line.get('bold') or short_centered or (text.isupper() and (ocr or len(text)<100)))
    if not layout:return None
    return {'kind':kind,'number':number,'title':title,'heading':text}

def audit_structure_candidates(lines,source):
    accepted=[]
    for i,line in enumerate(lines):
        if not re.match(r'^(?:CHAPTER|PART|SECTION|PROTOCOL)\b',norm_line(line['text']),re.I):continue
        result=structural_heading(line)
        CHAPTER_AUDIT.append({'source':source,'page':line['page'],'line_index':i,'original_line':line['text'],
            'accepted':bool(result),'reason':'number_anchored_structural_grammar_and_layout' if result else 'body_reference_or_no_true_structural_label',
            'bbox':line.get('bbox'),'bold':line.get('bold',False),'centered':line.get('centered',False)})
        if result:accepted.append((i,result))
    return accepted

def topic_label(chapter):
    rules = {'digital': r'electronic commerce|digital trade',
        'environment':r'environment|sustainable development', 'labour':r'labou?r',
        'ip':r'intellectual property', 'sps':r'sanitary|phytosanitary',
        'tbt':r'technical barriers|technical regulations|standards.*conformity',
        'origin':r'rules of origin|origin procedures', 'customs':r'customs|trade facilitation',
        'investment':r'investment', 'services':r'services|telecommunications',
        'procurement':r'procurement', 'disputes':r'dispute|settlement'}
    hits = [k for k,v in rules.items() if re.search(v, chapter.lower())]
    return hits[0] if len(hits)==1 else ''

def period(year):
    assert 1995 <= int(year) <= 2025, year
    return int(np.searchsorted(PERIOD_ENDS, int(year)))

def instrument_type(name, scope=''):
    name=name.lower()
    if 'UK_continuity' in scope: return 'continuity_by_reference' if 'by_reference' in scope else 'continuity_reproduced_maintext'
    if 'accession' in name or 'accession' in scope: return 'accession_instrument'
    if 'early_harvest' in scope: return 'early_harvest_arrangement'
    if 'sectoral' in scope: return 'sectoral_services_or_investment'
    return 'main_agreement'

GENERIC_LEGAL = set('shall party parties article articles agreement agreements chapter chapters paragraph paragraphs annex annexes accordance thereof thereto herein hereinafter referred including provided means provisions provision respect purposes pursuant subsection subparagraph subparagraphs section sections appendix appendices footnote footnotes'.split())
GENERIC_STOP = (set(ENGLISH_STOP_WORDS)|GENERIC_LEGAL)-{'not','no','without','shall','may','must'}
NAME_GENERIC = set('trade economic free agreement association common union community development partnership central south north east west southern republic kingdom states state comprehensive regional between the and of on establishing accession protocol interim continuity strategic political cooperation european island islands countries area services investment modernized'.split())

def geographic_stop(names):
    return set(t for name in names for t in raw_tokens(name))-NAME_GENERIC

def read_inputs():
    overlap=pd.read_csv(ROOT/'preflight/overlap_documents.csv',keep_default_na=False)
    names_path=ROOT/'sources/source_metadata_90.csv'
    names=pd.read_csv(names_path,keep_default_na=False) if names_path.exists() else pd.DataFrame()
    
    
    if len(names):
        key='filename' if 'filename' in names else 'source_file'
        nmap={r[key]:r for r in names.to_dict('records')}
    else:nmap={}
    sources=[]
    for row in overlap.to_dict('records'):
        row.update({k:v for k,v in nmap.get(row['filename'],{}).items() if str(v)!=''})
        row['source_id']='new_'+row['filename'][:8]+'_'+sha(row['filename'].encode())[:10]
        row['source_origin']='supplied_WTO_collection_90'
        row['source_archive']='upload/agreements.zip'
        row['source_xml']=row['filename']
        row['source_pdf']=row['filename'][:-4]+'.pdf'
        datecode=str(row['supplied_signature_date'])[:8]
        row['event_date']=datecode[:4]+'-'+datecode[4:6]+'-'+datecode[6:8]
        row['event_date_authority']='user_verified_filename_prefix'
        row['text_identity_link']=row.get('identity_link','')
        row['registry_only']='legacy_underlying_treaty' in row['scope_category']
        row['primary_exclusion_reason']='old_parent_body_supplied_for_new_accession_event' if row['registry_only'] else ''
        title=(row.get('agreement_name') or row.get('treaty_name') or row.get('document_title_manual') or '')
        row['treaty_name']=title
        row['instrument_type']=instrument_type(title,row['scope_category'])
        row['is_accession']=row['instrument_type']=='accession_instrument' or row['registry_only']
        row['is_continuity']=row['instrument_type'].startswith('continuity')
        sources.append(row)
    return sources

def read_tota(sources):
    records=[]; events=[]; xmlaudit=[]
    exact={s['text_identity_link']:s for s in sources if s['text_identity_link'].startswith('tota_') and not s['registry_only']}
    with zipfile.ZipFile(OLD_ARCHIVE) as z:
        for path in sorted(z.namelist()):
            if not path.endswith('.xml'):continue
            raw=z.read(path); r=etree.fromstring(raw); m=r.find('meta')
            info={k:m.findtext(k) or '' for k in ['name','language','date_signed','date_into_force','composition','region','wto_rta_id','treaty_identifier']}
            tid='tota_'+info['treaty_identifier'];signed=info['date_signed'];s=exact.get(tid)
            event_date=s['event_date'] if s else signed
            year=int(event_date[:4]); ins=instrument_type(info['name'])
            parties=[p.text for p in m.findall('parties_original/partyisocode') if p.text]
            name=info['name']; english=info['language']=='en'; in_window=1995<=year<=2025
            ev={'event_id':tid,'treaty_id':tid,'treaty_name':name,'event_date':event_date,
                'event_date_original_ToTA':signed,'event_date_authority':'user_verified_filename_prefix' if s else 'ToTA_date_signed',
                'date_conflict':bool(s and event_date!=signed),'source_origin':'ToTA_structured_XML',
                'source_archive':'upload/DATASET.zip','source':path,'source_sha256':sha(raw),
                'linked_new_source':s['source_xml'] if s else '', 'instrument_type':ins,
                'language':info['language'],'registry_only':not(english and in_window),
                'primary_exclusion_reason':'' if english and in_window else ('non_English' if not english else 'outside_1995_2025'),
                'parties_original_iso':json.dumps(parties),'n_parties':len(parties) if parties else np.nan,
                'n_parties_source':'ToTA_parties_original_country_codes',
                'us_party':int('USA' in parties or bool(re.search(r'\bUS\b|United States',name))),
                'eu_party':int(bool(re.search(r'\bEU\b|\bEC\b|\bEEC\b|European (?:Community|Union)',name))),
                'efta_party':int('EFTA' in name),'uk_party':int(bool(re.search(r'\bUK\b|United Kingdom',name))),
                'wto_rta_id':info['wto_rta_id'],'date_into_force':info['date_into_force']}
            events.append(ev);xmlaudit.append(dict(info,path=path,sha256=sha(raw),included=english and in_window))
            if not(english and in_window):continue
            for ci,c in enumerate(r.findall('body/chapter')):
                ch=c.get('name','')
                if ch.lower() in ['preamble','conclusion']:continue
                if re.match(r'^(?:annex|appendix|schedule)\b',ch,re.I):continue
                for ai,a in enumerate(c.findall('article')):
                    aid=a.get('article_identifier') or f'c{ci}_a{ai}'
                    text=clean('\n'.join(a.itertext()),{'source':path,'doc_id':tid+'_'+aid,'method':'ToTA_XML'})
                    records.append({'doc_id':tid+'_'+aid,'treaty_id':tid,'treaty_name':name,
                        'event_date':event_date,'event_date_original_ToTA':signed,'year':year,
                        'date_conflict':ev['date_conflict'],'event_date_authority':ev['event_date_authority'],
                        'chapter':ch,'article':a.get('number',''),'article_title':a.get('name',''),
                        'text':text,'source':path,'source_sha256':sha(raw),'source_origin':'ToTA_structured_XML',
                        'linked_new_source':s['source_xml'] if s else '',
                        'source_page_start':None,'source_page_end':None,'source_pages':[],
                        'instrument_scope':str(ci),'heading_rule':'ToTA_XML_article_element',
                        'label':topic_label(ch),'instrument_type':ins,'is_accession':ins=='accession_instrument',
                        'is_continuity':False,'is_incorporation_reproduction':tid=='tota_449',
                        'us_party':ev['us_party'],'eu_party':ev['eu_party'],'efta_party':ev['efta_party'],
                        'uk_party':ev['uk_party'],'n_parties':ev['n_parties'],'n_parties_source':ev['n_parties_source']})
    return records,events,xmlaudit

def held_pdf_lines(raw, source=''):
    doc = fitz.open(stream=raw, filetype='pdf')
    lines = []
    for page_no, page in enumerate(doc, 1):
        for block in page.get_text('dict')['blocks']:
            for line in block.get('lines', []):
                text = ''.join(s['text'] for s in line['spans']).strip()
                text = sanitize_line(text,{'source':source,'page':page_no,'method':'held_native'},line['bbox'],page.rect.height,page.rect.width)
                if not text:
                    continue
                
                if re.fullmatch(r'(?:[-–]?\s*\d+\s*[-–]?|\d+[-–]\d+)', text):
                    continue
                weighted = [(len(s['text'].strip()), bool((s.get('flags', 0) & 16) or
                             'bold' in s.get('font', '').lower()))
                            for s in line['spans'] if s['text'].strip()]
                weight = sum(w for w, _ in weighted)
                bold_weight = sum(w for w, b in weighted if b)
                bold = bold_weight / max(weight, 1) >= .8
                lines.append({'text': text, 'page': page_no, 'bold': bool(bold),
                              'weight': weight, 'bold_weight': bold_weight,
                              'bbox': tuple(line['bbox']),'page_width':page.rect.width,'page_height':page.rect.height,'centered':abs((line['bbox'][0]+line['bbox'][2])/2-page.rect.width/2)<45,'method':'held_native'})
    
    
    
    
    merged = []
    for line in lines:
        if (merged and line['page'] == merged[-1]['page'] and
            abs(line['bbox'][1] - merged[-1]['bbox'][1]) < 1.1 and
            line['bbox'][0] >= merged[-1]['bbox'][2] - 1):
            old = merged[-1]
            old['text'] += ' ' + line['text']
            old['weight'] += line['weight']
            old['bold_weight'] += line['bold_weight']
            old['bold'] = old['bold_weight'] / max(old['weight'], 1) >= .8
            old['bbox'] = (old['bbox'][0], min(old['bbox'][1], line['bbox'][1]),
                           line['bbox'][2], max(old['bbox'][3], line['bbox'][3]))
        else:
            merged.append(line.copy())
    return merged, len(doc)

def extract_held_articles(archive):
    folders = {'SOURCE2_RCEP': ('RCEP', 2020), 'SOURCE3_USMCA': ('USMCA', 2018),
               'SOURCE4_EPA': ('EU-Japan EPA', 2018),
               'SOURCE5_CPTPP': ('CPTPP', 2018),
               'SOURCE6_AfCFTA': ('AfCFTA core', 2018)}
    records, audit, crossrefs = [], [], []
    for name in sorted(archive.namelist()):
        if not name.endswith('.pdf'):
            continue
        family, year = folders[name.split('/')[0]]
        base = Path(name).name
        if ((family == 'CPTPP' and base.startswith(('0.', '00.'))) or
            (family == 'RCEP' and base.endswith('_00.pdf')) or
            (family == 'USMCA' and base.startswith('00_'))):
            audit.append({'source': name, 'family': family, 'excluded_preamble': True})
            continue
        raw = archive.read(name)
        lines, pages = held_pdf_lines(raw,name)
        headings = []
        protocol_no = 0
        for i, line in enumerate(lines):
            text = line['text']
            if family in {'RCEP', 'USMCA', 'CPTPP'}:
                
                
                
                match = re.match(r'^Article[ \t]*:?[ \t]+(\d+\.\d+)(?:[ \t]*:[ \t]*|[ \t]+)(.*)$', text, re.I)
                accepted = bool(match and line['bold'])
            elif family == 'EU-Japan EPA':
                match = re.fullmatch(r'ARTICLE[ \t]+(\d+\.\d+)[ \t]*', text)
                accepted = bool(match)
            else:
                match = re.fullmatch(r'Article[ \t]+(\d+)[ \t]*', text, re.I)
                accepted = bool(match and line['bold'])
            if not accepted:
                if re.match(r'(?i)^article\b', text):
                    crossrefs.append({'source': name, 'page': line['page'],
                                      'line': text, 'bold': line['bold']})
                continue
            number = match.group(1)
            if family == 'AfCFTA core' and number == '1':
                protocol_no += 1
            scope = str(protocol_no) if family == 'AfCFTA core' else number.split('.')[0]
            headings.append({'line_index': i, 'number': number, 'scope': scope,
                             'page': line['page'], 'heading': text})
        
        
        if headings:
            annex_idx = next((i for i in range(headings[0]['line_index'] + 1, len(lines))
                              if re.fullmatch(r'ANNEX\s+\d+[A-Z]?(?:[-–][A-Z0-9]+)?',
                                              lines[i]['text'])), len(lines))
            headings = [h for h in headings if h['line_index'] < annex_idx]
        else:
            annex_idx = len(lines)
        seen = set()
        for j, head in enumerate(headings):
            key = (head['scope'], head['number'])
            if key in seen:
                raise AssertionError(('Duplicate true heading', name, key))
            seen.add(key)
            start = head['line_index']
            end = headings[j + 1]['line_index'] if j + 1 < len(headings) else annex_idx
            
            
            if family == 'AfCFTA core':
                for ii in range(start + 1, end):
                    if re.match(r'^PROTOCOL\b', lines[ii]['text']) and lines[ii]['bold']:
                        end = ii
                        break
            if family in {'RCEP', 'USMCA', 'CPTPP'}:
                title = re.sub(r'^Article[ \t]*:?[ \t]+\d+\.\d+(?:[ \t]*:[ \t]*|[ \t]+)', '', head['heading'], flags=re.I)
                
                pos = start + 1
                while pos < end and lines[pos]['bold'] and not re.match(r'^(?:SECTION|CHAPTER|Article)\b', lines[pos]['text'], re.I):
                    title += ' ' + lines[pos]['text']
                    pos += 1
                body_start = pos
            else:
                pos = start + 1
                title_parts = []
                while pos < end:
                    t = lines[pos]['text']
                    if (not title_parts or lines[pos]['bold']) and not re.match(r'^\d+[.\)]', t):
                        title_parts.append(t)
                        pos += 1
                        
                        if family == 'EU-Japan EPA':
                            break
                    else:
                        break
                title = ' '.join(title_parts)
                body_start = pos
            
            for ii in range(body_start,end):
                true_structure=structural_heading(lines[ii])
                if true_structure:
                    BODY_BOUNDARY_AUDIT.append({'source':name,'article':head['number'],'page':lines[ii]['page'],
                        'original_line':lines[ii]['text'],'action':'trim_true_structure_held_case','structural_kind':true_structure['kind']})
                    end=ii;break
            text = clean('\n'.join(l['text'] for l in lines[body_start:end]),{'source':name,'article':head['number'],'method':'held_native'})
            if family == 'AfCFTA core':
                scope_names = {'1': 'Agreement establishing the AfCFTA',
                               '2': 'Protocol on Trade in Goods',
                               '3': 'Protocol on Trade in Services',
                               '4': 'Protocol on Rules and Procedures on the Settlement of Disputes'}
                chapter = scope_names.get(head['scope'], f'Instrument {head["scope"]}')
            elif family == 'EU-Japan EPA':
                chapter = 'Chapter ' + head['scope']
                for k in range(start - 1, -1, -1):
                    if re.fullmatch(r'CHAPTER\s+' + re.escape(head['scope']), lines[k]['text']):
                        chapter += ': ' + lines[k + 1]['text']
                        break
            else:
                chapter = re.sub(r'^\d+[. _-]*', '', Path(name).stem).replace('_', ' ').replace('-', ' ')
                if family == 'RCEP':
                    chapter = 'Chapter ' + head['scope']
                    for k in range(start - 1, -1, -1):
                        if re.fullmatch(r'CHAPTER\s+' + re.escape(head['scope']), lines[k]['text'], re.I):
                            chapter += ': ' + lines[k + 1]['text']
                            break
            slug = re.sub(r'[^a-z0-9]+', '_', family.lower()).strip('_')
            record = {'treaty_id': family, 'treaty_name': family, 'year': year,
                      'chapter': chapter, 'article': head['number'],
                      'article_title': clean(title,{'source':name,'article':head['number'],'method':'held_native_title'}), 'text': text,
                      'doc_id': f'case_{slug}_{head["scope"]}_{head["number"]}',
                      'source': name, 'group': 'contemporary', 'label': topic_label(chapter),
                      'split': 'external', 'period': 4, 'source_page_start': head['page'],
                      'source_page_end': lines[end - 1]['page'] if end > start + 1 else head['page'],
                      'instrument_scope': head['scope'], 'heading': head['heading'],
                      'raw_words': len(re.findall(r'\b[a-z][a-z]+\b', text.lower())),
                      'v1_eligible': False, 'heading_rule': 'font-and-line-audited-v2'}
            records.append(record)
        byscope = collections.defaultdict(list)
        for h in headings:
            byscope[h['scope']].append(int(h['number'].split('.')[-1]))
        audit.append({'source': name, 'family': family, 'pages': pages,
                      'sha256': hashlib.sha256(raw).hexdigest(),
                      'heading_count': len(headings), 'excluded_preamble': False,
                      'scope_sequences': json.dumps(dict(byscope)),
                      'sequence_gaps': json.dumps({s: sorted(set(range(1, max(ns) + 1)) - set(ns))
                                                   for s, ns in byscope.items()}),
                      'annex_truncated': annex_idx < len(lines)})
    return pd.DataFrame(records), pd.DataFrame(audit), pd.DataFrame(crossrefs)

def read_held_megas(sources):
    
    
    
    with zipfile.ZipFile(OLD_ARCHIVE) as archive:
        held,heldaudit,heldreject=extract_held_articles(archive)
    heldaudit.to_csv(OUT/'held_pdf_scope_audit.csv',index=False)
    heldreject.to_csv(OUT/'held_rejected_heading_candidates.csv',index=False)
    with zipfile.ZipFile(OLD_ARCHIVE) as z:
        held_hashes={path:sha(z.read(path)) for path in held.source.unique()}
    source_by_case={s['text_identity_link']:s for s in sources if s['text_identity_link'] in {'CPTPP','AfCFTA core','EU-Japan EPA'}}
    rows=[];events=[]
    for case,grp in held.groupby('treaty_id',sort=False):
        src=source_by_case.get(case)
        date=src['event_date'] if src else {'RCEP':'2020-11-15','USMCA':'2018-11-30'}[case]
        tid={'RCEP':'held_rcep_2020','USMCA':'held_usmca_2018','CPTPP':'held_cptpp_2018','AfCFTA core':'held_afcfta_2018','EU-Japan EPA':'held_eu_japan_2018'}[case]
        name=src['treaty_name'] if src else case
        flags={'us_party':int(case=='USMCA'),'eu_party':int(case=='EU-Japan EPA'),'efta_party':0,'uk_party':0}
        ev={'event_id':tid,'treaty_id':tid,'treaty_name':name,'event_date':date,
            'event_date_original_ToTA':'','event_date_authority':'user_verified_filename_prefix' if src else 'held_instrument_signature_date',
            'date_conflict':False,'source_origin':'held_maintext_PDFs','source_archive':'upload/DATASET.zip',
            'source':';'.join(sorted(grp.source.unique())),'linked_new_source':src['source_xml'] if src else '',
            'instrument_type':'main_agreement','language':'en','registry_only':False,
            'primary_exclusion_reason':'','n_parties':np.nan,'n_parties_source':'not_harmonized',**flags}
        events.append(ev)
        for r in grp.to_dict('records'):
            row={k:v for k,v in r.items() if k in ['chapter','article','article_title','text','source','source_page_start','source_page_end','instrument_scope','heading','heading_rule','label']}
            row.update({'doc_id':tid+'_'+r['doc_id'],'treaty_id':tid,'treaty_name':name,
                'event_date':date,'year':int(date[:4]),'event_date_original_ToTA':'','date_conflict':False,
                'event_date_authority':ev['event_date_authority'],'source_origin':'held_maintext_PDFs',
                'linked_new_source':src['source_xml'] if src else '',
                'source_sha256':held_hashes[r['source']],
                'source_pages':list(range(int(r['source_page_start']),int(r['source_page_end'])+1)),
                'instrument_type':'main_agreement','is_accession':False,'is_continuity':False,
                'is_incorporation_reproduction':case=='CPTPP','n_parties':np.nan,'n_parties_source':'not_harmonized',**flags})
            rows.append(row)
    
    
    
    src=source_by_case['CPTPP']
    core_source=dict(src,source_id='held_cptpp_2018',source_origin='held_maintext_PDFs')
    path='SOURCE5_CPTPP/00. Comprehensive-and-Progressive-Agreement-for-Trans-Pacific-Partnership-CPTPP.pdf'
    with zipfile.ZipFile(OLD_ARCHIVE) as z:
        raw=z.read(path);lines,_=native_lines(raw,[[2,4]],path)
    core,heads,_=parse_articles(lines,core_source,{'allow_regular_heading':True})
    assert [h['number'] for h in heads]==[str(i) for i in range(1,8)]
    for row in core:
        row.update({'source':path,'source_origin':'held_maintext_PDFs','source_sha256':sha(raw),
            'instrument_scope':'CPTPP_core','chapter':'CPTPP core incorporation agreement',
            'is_incorporation_reproduction':False,'heading_rule':'font_line_audited_CPTPP_core_Articles1_7'})
    rows.extend(core)
    return rows,events

def load_boundary_manifest():
    path=ROOT/'preflight/native_boundary_candidates.json'
    if not path.exists():raise FileNotFoundError('Audited native scope manifest not ready: '+str(path))
    manifest=json.loads(path.read_text())
    if isinstance(manifest,dict) and 'sources' in manifest:manifest=manifest['sources']
    if isinstance(manifest,dict) and 'documents' in manifest:manifest=manifest['documents']
    if isinstance(manifest,list):return {r.get('source_file',r.get('filename','')):r for r in manifest}
    return manifest

def native_lines(raw, page_ranges, source=''):
    doc=fitz.open(stream=raw,filetype='pdf');lines=[]
    use_pages={n for a,b in page_ranges for n in range(a,b+1)}
    for number in sorted(use_pages):
        page=doc[number-1]
        for block in page.get_text('dict')['blocks']:
            for line in block.get('lines',[]):
                txt=''.join(s['text'] for s in line['spans']).strip()
                txt=sanitize_line(txt,{'source':source,'page':number,'method':'pymupdf_native'},line['bbox'],page.rect.height,page.rect.width)
                if not txt or re.fullmatch(r'(?:[-–]?\s*\d+\s*[-–]?|\d+[-–]\d+|[IVXLC]+)',txt):continue
                spans=[s for s in line['spans'] if s['text'].strip()]
                if re.match(r'^(?:Article|ARTICLE|CHAPTER|Chapter|PART|Part|SECTION|Section)',txt) and spans:
                    main_size=max(s['size'] for s in spans)
                    txt=norm_line(''.join(s['text'] for s in spans if not(s.get('flags',0)&1) and not(s['text'].strip().isdigit() and s['size']<main_size*.8)))
                weight=sum(len(s['text'].strip()) for s in spans)
                bw=sum(len(s['text'].strip()) for s in spans if (s.get('flags',0)&16) or 'bold' in s.get('font','').lower())
                lines.append({'text':txt,'page':number,'bold':bw/max(weight,1)>=.8,
                    'weight':weight,'bold_weight':bw,'bbox':list(line['bbox']),
                    'font_size':max((s['size'] for s in spans),default=0),'page_width':page.rect.width,'page_height':page.rect.height,
                    'centered':abs((line['bbox'][0]+line['bbox'][2])/2-page.rect.width/2)<45,
                    'italic':all('italic' in s.get('font','').lower() or bool(s.get('flags',0)&2) for s in spans),
                    'method':'pymupdf_native'})
    merged=[]
    for line in lines:
        if (merged and line['page']==merged[-1]['page'] and abs(line['bbox'][1]-merged[-1]['bbox'][1])<1.1 and line['bbox'][0]>=merged[-1]['bbox'][2]-1):
            old=merged[-1];old['text']+=' '+line['text'];old['weight']+=line['weight'];old['bold_weight']+=line['bold_weight']
            old['bold']=old['bold_weight']/max(old['weight'],1)>=.8;old['bbox'][2]=line['bbox'][2]
        else:merged.append(line.copy())
    return merged,len(doc)

HEAD_RE=re.compile(r'^(?:ARTICLE|Article|article)\s*:?\s*([0-9]+(?:\.[0-9]+)*[A-Z]?|[IVXLC]+)(?:\s*([:;])\s*(.*?)|\s+(.*?))?\s*$')

def article_candidates(lines, rule=None):
    out=[];reject=[]
    for i,line in enumerate(lines):
        text=line['text']
        
        
        parse_text=re.sub(r'^(Article|ARTICLE)\.\s*(?=\d)',r'\1 ',text)
        parse_text=re.sub(r'(?<=\d)\.\s+(?=\d)', '.',parse_text)
        if line['method'].startswith('tesseract'):
            parse_text=re.sub(r'^(Article|ARTICLE)\s+(\d+)\s+(\d+)(?=\s*[:;])',r'\1 \2.\3',parse_text)
        m=HEAD_RE.match(parse_text)
        if not m:continue
        number=m.group(1);tail=(m.group(3) or m.group(4) or '').strip()
        standalone=not tail
        allcaps=bool(re.match(r'^ARTICLE',text))
        ocr=line['method'].startswith('tesseract')
        
        
        
        accepted=bool((line['bold'] and (standalone or not tail.startswith('('))) or
            (standalone and (allcaps or line.get('centered'))) or
            (line.get('italic') and (standalone or m.group(2))) or (ocr and (standalone or m.group(2))))
        if rule and rule.get('allow_regular_heading') and (standalone or m.group(2) or (tail and tail[0].isupper() and not tail.startswith(('In accordance','The Parties','For purposes')))):
            accepted=True
        item={'line_index':i,'number':number,'tail':tail,'page':line['page'],
            'heading':text,'bold':line['bold'],'method':line['method']}
        (out if accepted else reject).append(item)
    return out,reject

def roman_number(s):
    values={'I':1,'V':5,'X':10,'L':50,'C':100}
    return sum((-values[c] if i+1<len(s) and values[c]<values[s[i+1]] else values[c]) for i,c in enumerate(s))

def select_sequence(candidates):
    
    
    
    selected=[];rejected=[];last_by_scope={};scope_index=0;last_scope=''
    for h in candidates:
        ns=h['number'].split('.');base='.'.join(ns[:-1]) if len(ns)>1 else 'global'
        final=re.match(r'\d+',ns[-1]);num=int(final.group()) if final else roman_number(ns[-1])
        key=base
        suffix_match=re.search(r'[A-Z]$',ns[-1]) if final else None
        suffix_rank=ord(suffix_match.group())-64 if suffix_match else 0
        order=(num,suffix_rank)
        if key in last_by_scope and num==1 and last_by_scope[key][0]>1:
            
            
            if base=='global':scope_index+=1;last_by_scope={}
        prev=last_by_scope.get(key)
        if prev is not None and order<=prev:
            rejected.append(dict(h,reject_reason='non_increasing_same_scope'));continue
        
        
        if h['method'].startswith('tesseract') and prev is not None and num>prev[0]+1:
            rejected.append(dict(h,reject_reason='OCR_out_of_sequence_future_reference'));continue
        last_by_scope[key]=order
        h=dict(h,scope=f'{scope_index}:{base}',sequence_number=num)
        selected.append(h);last_scope=base
    return selected,rejected

def parse_articles(lines, source, boundary):
    structure_heads=audit_structure_candidates(lines,source['source_pdf'])
    candidates,rejects=article_candidates(lines,boundary)
    if boundary.get('accepted_heading_candidates'):
        trusted=[]
        for approved in boundary['accepted_heading_candidates']:
            choices=[(i,l) for i,l in enumerate(lines) if l['page']==approved['p'] and l.get('bbox') and abs(l['bbox'][1]-approved['y'])<1.5 and re.match(r'^ART|^Art',l['text'])]
            if not choices:
                raise AssertionError(('Audited native heading not matched',source['source_xml'],approved))
            i,l=min(choices,key=lambda il:abs(il[1]['bbox'][0]-approved['x']))
            number=approved['article_id']
            tail=re.sub(r'(?i)^art(?:icles?|ice)?\.?\s*','',l['text'])
            numberpat=r'[. :]*'.join(re.escape(n) for n in number.split('.'))
            tail=re.sub(r'^'+numberpat+r'(?:\s*[:;|.]\s*|\s+|$)','',tail).strip()
            if re.fullmatch(r'[^A-Za-z]*',tail):tail=''
            trusted.append({'line_index':i,'number':number,'tail':tail,'page':l['page'],'heading':l['text'],'bold':l['bold'],'method':l['method'],'source_approved_heading':approved['text']})
        trusted_indices={h['line_index'] for h in trusted}
        rejects=[dict(h,reject_reason='not_in_source_audited_main_heading_allowlist') for h in candidates+rejects if h['line_index'] not in trusted_indices]
        candidates=sorted(trusted,key=lambda h:h['line_index'])
    heads,seq_reject=select_sequence(candidates);rejects+=seq_reject
    rows=[]
    
    
    repeats=collections.Counter(l['text'] for l in lines if l.get('bbox') and (l['bbox'][1]<50 or l['bbox'][1]>750))
    for j,h in enumerate(heads):
        start=h['line_index'];end=heads[j+1]['line_index'] if j+1<len(heads) else len(lines)
        pos=start+1;title=h['tail']
        if not title and pos<end:
            t=lines[pos]['text']
            if (len(raw_tokens(t))<=18 and not re.match(r'^(?:\d+[.\)]|[a-z]\)|The Parties\b|For (?:the )?purposes\b)',t)
                and not t.endswith(('.', ';')) and not HEAD_RE.match(t)):
                title=t;pos+=1
                while pos<end and lines[pos]['bold'] and not re.match(r'^(?:\d+[.\)]|CHAPTER|SECTION|PART|Article|ARTICLE)\b',lines[pos]['text']):
                    title+=' '+lines[pos]['text'];pos+=1
        elif title:
            while pos<end and lines[pos]['bold'] and not re.match(r'^(?:\d+[.\)]|CHAPTER|SECTION|PART|Article|ARTICLE)\b',lines[pos]['text']):
                title+=' '+lines[pos]['text'];pos+=1
        body=[];used=[]
        for line in lines[pos:end]:
            t=line['text']
            legacy_break=bool(re.match(r'^(?:CHAPTER|PART|PROTOCOL)\s+(?:[IVXLC]+|\d+|[A-Z]+)\b',t) and (line['bold'] or line.get('centered') or t.isupper()))
            true_head=structural_heading(line)
            if true_head and true_head['kind']=='SECTION':true_head=None
            if legacy_break or true_head:
                BODY_BOUNDARY_AUDIT.append({'source':source['source_pdf'],'article':h['number'],'page':line['page'],'original_line':t,
                    'legacy_break':legacy_break,'corrected_break':bool(true_head),'action':'trim_true_structure' if true_head else 'recover_body_after_false_structure'})
            if true_head:break
            if repeats[t]>=3 and line.get('bbox') and (line['bbox'][1]<50 or line['bbox'][1]>750):
                BODY_BOUNDARY_AUDIT.append({'source':source['source_pdf'],'article':h['number'],'page':line['page'],'original_line':t,
                    'legacy_break':False,'corrected_break':False,'action':'retain_nonmetadata_repeated_margin_line'})
            body.append(t);used.append(line['page'])
        text=clean('\n'.join(body),{'source':source['source_pdf'],'article':h['number'],'page':h['page'],'method':'article_body'});chapter=''
        eligible_structure=[(k,st) for k,st in structure_heads if k<start and st['kind'] in {'CHAPTER','PART','PROTOCOL'}]
        if eligible_structure:
            k,st=eligible_structure[-1];chapter=st['heading']
            if not st['title'] and k+1<start:
                candidate=lines[k+1]
                short_title=(len(raw_tokens(candidate['text']))<=18 and not HEAD_RE.match(candidate['text']) and not re.match(r'^\d+[.\)]',candidate['text']))
                if short_title and (candidate['text'].isupper() or candidate.get('bold') or candidate.get('italic')):
                    chapter+=': '+candidate['text']
        row={'doc_id':source['source_id']+'_s'+h['scope'].replace(':','_')+'_a'+h['number'],
            'treaty_id':source['source_id'],'treaty_name':source['treaty_name'],
            'event_date':source['event_date'],'event_date_authority':source['event_date_authority'],
            'event_date_original_ToTA':'','year':int(source['event_date'][:4]),'date_conflict':False,
            'chapter':chapter,'article':h['number'],'article_title':clean(title,{'source':source['source_pdf'],'article':h['number'],'method':'article_title'}),'text':text,
            'source':source['source_pdf'],'linked_new_source':source['source_xml'],
            'source_origin':'supplied_WTO_collection_90','source_sha256':source.get('source_pdf_sha256',''),
            'source_page_start':h['page'],'source_page_end':max(used or [h['page']]),
            'source_pages':sorted(set([h['page']]+used)),'instrument_scope':h['scope'],
            'heading':h['heading'],'heading_rule':'audited_mainbody_ranges_font_line_sequence',
            'label':topic_label(chapter),'instrument_type':source['instrument_type'],
            'is_accession':bool(source['is_accession']),'is_continuity':bool(source['is_continuity']),
            'is_incorporation_reproduction':False,'n_parties':source.get('n_parties',np.nan),
            'n_parties_source':source.get('n_parties_status','not_harmonized'),
            **{k:int(source.get(k,0) or 0) for k in ['us_party','eu_party','efta_party','uk_party']}}
        rows.append(row)
    return rows,heads,rejects

def family_crosswalk(df, sources):
    ids=set(df.treaty_id);parent={i:i for i in ids};links=[]
    def root(x):
        if x not in parent:parent[x]=x
        while parent[x]!=x:parent[x]=parent[parent[x]];x=parent[x]
        return x
    def link(a,b,reason):
        ra,rb=root(a),root(b)
        if ra!=rb:parent[max(ra,rb)]=min(ra,rb)
        links.append({'treaty_id':a,'linked_treaty_id':b,'relationship':reason})
    newbyname={s['treaty_name']:s['source_id'] for s in sources}
    byprefix={s['source_xml'][:8]:s['source_id'] for s in sources}
    
    
    for a,b in [('tota_441','tota_440'),('tota_444','tota_440'),('tota_426','tota_85'),
        ('tota_190','tota_189'),('tota_191','tota_189'),('tota_192','tota_189'),
        ('tota_48','tota_189'),('tota_4','tota_189'),
        ('held_cptpp_2018','tota_449')]:link(a,b,'explicit_parent_accession_or_replacement')
    replacements={'20180625_EFTA-Turkey':'tota_118','20190502_':'tota_55','20231213_':'tota_29',
        '20161111_':'tota_395','20181221_OJ_':'tota_411','20200507_':'tota_411',
        '20230716_':'held_cptpp_2018','20231218_':'eu_eac_2014'}
    for s in sources:
        for prefix,base in replacements.items():
            if s['source_xml'].startswith(prefix):link(s['source_id'],base,'explicit_modernized_accession_or_incorporation')
    ukparents={'20190130':'tota_29','20190131':'tota_103','20190211':'tota_131','20190218_CS_Israel':'tota_84',
        '20190218_MS_':'tota_102','20190515':'tota_395','20190718':'tota_388','20191004':'tota_98',
        '20191021':'tota_427','20191026':'tota_83','20191105':'tota_61','20191203':'eu_kosovo_2015',
        '20200919':'tota_57','20201008':'tota_392','20201203':'tota_68','20201205':'tota_40',
        '20201208':'eu_eac_2014','20201215':'tota_65','20201228':'tota_391','20201229_CS_Turkey':'tota_109',
        '20210205':'tota_11','20210302':'tota_448','20210416':'tota_402'}
    newparentprefix={'20201210':'20181019','20201222':'20161030','20201229_CS_Viet':'20190630'}
    for s in sources:
        if not s['is_continuity']:continue
        for prefix,base in ukparents.items():
            if s['source_xml'].startswith(prefix):link(s['source_id'],base,'UK_continuity_explicit_EU_parent')
        for prefix,oldprefix in newparentprefix.items():
            if s['source_xml'].startswith(prefix):link(s['source_id'],byprefix[oldprefix],'UK_continuity_explicit_EU_parent')
    
    
    names=df[['treaty_id','treaty_name']].drop_duplicates()
    variants=collections.defaultdict(list)
    for tid,name in names.itertuples(index=False,name=None):
        if not re.search(r'\b(?:EC|EU|EEC)\s*[-–]',name):continue
        key=re.sub(r'^(?:EC|EU|EEC)\s*[-–]\s*','EU-',name)
        key=re.sub(r'\s+(?:Europe|Interim|Association|Cooperation)?\s*Agreement(?: of \d{4})?.*$','',key,flags=re.I)
        variants[key.lower()].append(tid)
    for tids in variants.values():
        for tid in tids[1:]:link(tid,tids[0],'same_bilateral_EC_EU_documentary_sequence')
    mapping={tid:'family_'+root(tid) for tid in ids}
    return mapping,pd.DataFrame(links)

def assign_split(df):
    fam=df[['family_id','period']].drop_duplicates().groupby('family_id').period.median().round().astype(int).reset_index()
    
    
    
    strat=fam.period if fam.period.value_counts().min()>=5 else None
    tr,other=train_test_split(fam,test_size=.4,random_state=SEED,stratify=strat)
    strat2=other.period if other.period.value_counts().min()>=2 else None
    va,te=train_test_split(other,test_size=.5,random_state=SEED,stratify=strat2)
    mapping={**dict.fromkeys(tr.family_id,'train'),**dict.fromkeys(va.family_id,'validation'),**dict.fromkeys(te.family_id,'test')}
    return df.family_id.map(mapping),fam.assign(split=fam.family_id.map(mapping))

def make_counts(df, sequences, name, fit_mask, stop):
    prepared=[' '.join(t for t in seq if t not in stop) for seq in sequences]
    vec=CountVectorizer(tokenizer=str.split,preprocessor=None,token_pattern=None,lowercase=False,
        min_df=6,max_df=.75,max_features=5000)
    vec.fit([prepared[i] for i in np.flatnonzero(fit_mask)])
    matrix=vec.transform(prepared).astype(np.float32)
    sparse.save_npz(OUT/f'counts_{name}.npz',matrix)
    (OUT/f'vocabulary_{name}.json').write_text(json.dumps(vec.get_feature_names_out().tolist(),ensure_ascii=False,indent=2))
    (OUT/f'stopwords_{name}.json').write_text(json.dumps(sorted(stop),indent=2))
    df['tokens_'+name]=np.asarray(matrix.sum(1)).ravel().astype(int)
    return matrix,{'name':name,'rows':matrix.shape[0],'vocabulary_size':matrix.shape[1],
        'fit_articles':int(fit_mask.sum()),'min_df':6,'max_df':.75,
        'phrase_features':sum('_' in x for x in vec.get_feature_names_out())}

def write_json(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,default=lambda x:int(x) if isinstance(x,np.integer) else str(x)))

def read_new(sources,boundaries):
    rows=[];events=[];headingaudit=[];rejected=[];scopeaudit=[]
    reuse={'CPTPP':'held_cptpp_2018','AfCFTA core':'held_afcfta_2018','EU-Japan EPA':'held_eu_japan_2018'}
    with zipfile.ZipFile(PDF_ARCHIVE) as pz,zipfile.ZipFile(NEW_ARCHIVE) as xz:
        for s in sources:
            rawxml=xz.read(s['source_xml']);s['source_xml_sha256']=sha(rawxml)
            ev={k:v for k,v in s.items() if k not in ['first_three_page_excerpt']}
            ev.update({'event_id':s['source_id'],'treaty_id':s['source_id'],'source':s['source_xml'],'language':'en','date_conflict':bool(s['text_identity_link'].startswith('tota_') and not s['registry_only'] and str(s.get('linked_original_metadata_date',''))!=s['event_date'])})
            if s['registry_only']:
                ev['representation_role']='registry_only_old_parent_body';ev['primary_treaty_id']=s['text_identity_link'];events.append(ev);continue
            if s['text_identity_link'].startswith('tota_'):
                ev['representation_role']='exact_instrument_duplicate_source_use_structured_ToTA'
                ev['primary_treaty_id']=s['text_identity_link'];events.append(ev);continue
            if s['text_identity_link'] in reuse:
                ev['representation_role']='exact_instrument_duplicate_source_use_audited_held_maintext'
                ev['primary_treaty_id']=reuse[s['text_identity_link']];events.append(ev);continue
            raw=pz.read(s['source_pdf']);s['source_pdf_sha256']=sha(raw)
            audit_starts=(len(CLEANING_AUDIT),len(CHAPTER_AUDIT),len(BODY_BOUNDARY_AUDIT))
            cache_dir=OUT/'parse_cache';cache_dir.mkdir(exist_ok=True)
            cache_file=cache_dir/(s['source_id']+'.json')
            cache_key=sha(json.dumps({'parse_version':NORMALIZATION_RULESET,'source':s,'boundary':boundaries.get(s['source_pdf'],{} )},sort_keys=True,default=str).encode())
            cached=json.loads(cache_file.read_text()) if cache_file.exists() else {}
            if cached.get('key')==cache_key:
                parsed,heads,reject,scope=cached['parsed'],cached['heads'],cached['rejects'],cached['scope']
                CLEANING_AUDIT.extend(cached.get('cleaning_audit',[]));CHAPTER_AUDIT.extend(cached.get('chapter_audit',[]));BODY_BOUNDARY_AUDIT.extend(cached.get('body_boundary_audit',[]))
                rows.extend(parsed);headingaudit.extend({'source':s['source_pdf'],**h} for h in heads)
                rejected.extend({'source':s['source_pdf'],**h} for h in reject);scopeaudit.append(scope)
                ev.update({'source_pdf_sha256':s['source_pdf_sha256'],'representation_role':'distinct_observed_instrument','primary_treaty_id':s['source_id'],'registry_only':False,'primary_exclusion_reason':''})
                events.append(ev);print(s['source_xml'],len(parsed),'articles cached',flush=True);continue
            recovered=ROOT/'recovered_pages'/(s['source_xml'][:-4]+'.jsonl')
            if recovered.exists():
                pages=[json.loads(line) for line in recovered.read_text().split('\n') if line.strip()]
                lines=[]
                for page in pages:
                    if page['scope']!='main_text':continue
                    assert page['source_pdf_sha256']==s['source_pdf_sha256']
                    for ln in page['text'].splitlines():
                        txt=sanitize_line(ln,{'source':s['source_pdf'],'page':int(page['page_number']),'method':page['method']})
                        if not txt or re.fullmatch(r'(?:[-–]?\s*\d+\s*[-–]?|\d+[-–]\d+)',txt):continue
                        lines.append({'text':txt,'page':int(page['page_number']),'bold':False,'method':page['method']})
                boundary={'allow_regular_heading':True,'source':'audited_recovered_page_scope'}
                page_ranges=[]
                for n in sorted({l['page'] for l in lines}):
                    if page_ranges and n==page_ranges[-1][1]+1:page_ranges[-1][1]=n
                    else:page_ranges.append([n,n])
                totalpages=int(s['pages'])
            else:
                boundary=boundaries.get(s['source_pdf'],boundaries.get(s['source_xml']))
                if not boundary:raise KeyError('No audited boundary for '+s['source_pdf'])
                page_ranges=boundary.get('mainbody_ranges',boundary.get('main_body_ranges',boundary.get('page_ranges')))
                if not page_ranges:raise ValueError('No mainbody ranges: '+s['source_pdf'])
                assert boundary.get('source_pdf_sha256',s['source_pdf_sha256'])==s['source_pdf_sha256']
                lines,totalpages=native_lines(raw,page_ranges,s['source_pdf'])
                cutoff=boundary.get('signature_start')
                if cutoff:
                    kept=[]
                    for line in lines:
                        after=(line['page']>cutoff['page'] or (line['page']==cutoff['page'] and line['bbox'][1]>=cutoff['y']))
                        if after:CLEANING_AUDIT.append({'source':s['source_pdf'],'page':line['page'],'action':'line_removed','reason':'source_verified_signature_block_boundary','original_line':line['text'],'cleaned_line':'','url_span_count':0,'bbox':line['bbox']})
                        else:kept.append(line)
                    lines=kept
            parsed,heads,reject=parse_articles(lines,s,boundary)
            rows.extend(parsed)
            for h in heads:headingaudit.append({'source':s['source_pdf'],**h})
            for h in reject:rejected.append({'source':s['source_pdf'],**h})
            scopes=collections.defaultdict(list)
            for h in heads:scopes[h['scope']].append(h['sequence_number'])
            gaps={k:sorted(set(range(1,max(v)+1))-set(v)) for k,v in scopes.items() if v}
            scopeaudit.append({'source':s['source_pdf'],'treaty_id':s['source_id'],'treaty_name':s['treaty_name'],
                'source_pages':totalpages,'mainbody_ranges':json.dumps(page_ranges),'heading_count':len(heads),
                'article_count':len(parsed),'sequence_gaps':json.dumps({k:v for k,v in gaps.items() if v}),
                'source_pdf_sha256':s['source_pdf_sha256'],'boundary_evidence':json.dumps({k:v for k,v in boundary.items() if k!='accepted_heading_candidates'},ensure_ascii=False)})
            write_json(cache_file,{'key':cache_key,'parsed':parsed,'heads':heads,'rejects':reject,'scope':scopeaudit[-1],
                'cleaning_audit':CLEANING_AUDIT[audit_starts[0]:],'chapter_audit':CHAPTER_AUDIT[audit_starts[1]:],'body_boundary_audit':BODY_BOUNDARY_AUDIT[audit_starts[2]:]})
            ev.update({'source_pdf_sha256':s['source_pdf_sha256'],'representation_role':'distinct_observed_instrument',
                'primary_treaty_id':s['source_id'],'registry_only':False,'primary_exclusion_reason':''})
            events.append(ev)
            print(s['source_xml'],len(parsed),'articles',flush=True)
    return rows,events,headingaudit,rejected,scopeaudit

def write_normalization_audits(df):
    
    
    for name,records in [('source_cleaning_audit',CLEANING_AUDIT),('chapter_candidate_audit',CHAPTER_AUDIT),('article_body_boundary_audit',BODY_BOUNDARY_AUDIT)]:
        with (OUT/(name+'.jsonl')).open('w') as f:
            for record in records:f.write(json.dumps(record,ensure_ascii=True)+'\n')
    clean_df=pd.DataFrame(CLEANING_AUDIT)
    if len(clean_df):
        clean_df.groupby(['source','action','reason'],dropna=False).agg(events=('reason','size'),URL_spans=('url_span_count','sum')).reset_index().to_csv(OUT/'source_cleaning_counts.csv',index=False)
    noise=['http','https','www','europa','agree_internation','eli','oj','unio','official','journal','data']
    rows=[]
    for branch in ['joint_full','benchmark','joint_light_boilerplate']:
        matrix=sparse.load_npz(OUT/f'counts_{branch}.npz');vocab=json.loads((OUT/f'vocabulary_{branch}.json').read_text());lookup={w:i for i,w in enumerate(vocab)}
        for word in noise:
            if word in lookup:
                col=matrix[:,lookup[word]].toarray().ravel();eligible=df.eligible_benchmark if branch=='benchmark' else df.eligible_primary
                inds=np.flatnonzero((col>0)&eligible.to_numpy())
                rows.append({'branch':branch,'word':word,'in_vocabulary':True,'eligible_tokens':int(col[eligible].sum()),'eligible_documents':len(inds),
                    'examples':json.dumps(df.iloc[inds[:5]].doc_id.tolist())})
            else:rows.append({'branch':branch,'word':word,'in_vocabulary':False,'eligible_tokens':0,'eligible_documents':0,'examples':'[]'})
    pd.DataFrame(rows).to_csv(OUT/'publication_noise_feature_audit.csv',index=False)
    summary={'ruleset':NORMALIZATION_RULESET,'line_or_URL_events':len(CLEANING_AUDIT),
        'removed_lines':sum(r['action']=='line_removed' for r in CLEANING_AUDIT),
        'removed_URL_spans':sum(r.get('url_span_count',0) for r in CLEANING_AUDIT),
        'chapter_candidates':len(CHAPTER_AUDIT),'chapter_candidates_rejected':sum(not r['accepted'] for r in CHAPTER_AUDIT),
        'body_boundary_actions':dict(collections.Counter(r['action'] for r in BODY_BOUNDARY_AUDIT)),
        'semantic_data_is_not_a_stopword':all('data' not in json.loads((OUT/f'stopwords_{b}.json').read_text()) for b in ['joint_full','benchmark','joint_light_boilerplate']),
        'no_URL_strings_remaining':not df.text.str.contains(r'https?://|www\.',case=False,regex=True).any(),
        'scope':'Strict full publication metadata lines and URL substrings removed; exact witness/faith concluding formulas and source-verified signature page/span blocks removed; number-anchored structural headings govern chapter metadata and article tails; broad repeated-margin deletion disabled. Surrounding legal wording, OJ citations, semantic data and the verified RCEP20.9 footnote2 are retained. No global Done/Signed deletion.'}
    write_json(OUT/'normalization_summary.json',summary)

def write_attachment_scope_exclusions():
    records=[]
    member='SOURCE1_AGREEMENTS_BEFORE_2015/xml/pta_348.xml'
    with zipfile.ZipFile(OLD_ARCHIVE) as z:raw=z.read(member)
    root=etree.fromstring(raw)
    article=next(a for a in root.findall('body/chapter/article') if a.get('article_identifier')=='26799')
    text='\n'.join(article.itertext());start=concluding_tail_start(text)
    assert start is not None
    tail=text[start:];attachment=re.search(r'(?m)^\s*PROTOCOL TO THE AGREEMENT ON',tail)
    assert attachment
    records.append({'doc_id':'tota_348_26799','treaty_id':'tota_348','treaty_name':root.findtext('meta/name'),
        'source_archive':'upload/DATASET.zip','source_member':member,'source_sha256':sha(raw),
        'source_unit':'unnumbered XML witness record with appended, unsegmented trade/commerce/transit protocol',
        'scope_exclusion_class':'substantive_post_signature_attachment_outside_numbered_main_article_unit',
        'scope_reason':'The appended protocol has substantive trade and transit rules but is not segmented into the main numbered article units represented by this XML record. Preserve it separately; do not treat the entire witness-plus-protocol record as a single main article.',
        'full_removed_tail_text':tail,'substantive_attachment_text':tail[attachment.start():],
        'is_nonsemantic_noise':False,'retained_in_primary_fit':False,'retained_in_benchmark_fit':False})
    member='20201210_CS_Singapore_1.2020_Free_Trade_Agreement.pdf'
    with zipfile.ZipFile(PDF_ARCHIVE) as z:raw=z.read(member)
    doc=fitz.open(stream=raw,filetype='pdf')
    text='\n'.join(doc[n-1].get_text() for n in range(4,12));start=concluding_tail_start(text)
    assert start is not None
    tail=text[start:];attachment=re.search(r'(?m)^\s*JOINT DECLARATION',tail)
    assert attachment
    records.append({'doc_id':'new_20201210_8d489d4ec9_s0_global_a9','treaty_id':'new_20201210_8d489d4ec9',
        'treaty_name':'United Kingdom - Singapore','article':'9','source_archive':str(PDF_ARCHIVE.relative_to(PROJECT)),
        'source_member':member,'source_sha256':sha(raw),'physical_page_span':[8,11],
        'source_unit':'Article9 followed by signing block and joint declarations',
        'scope_exclusion_class':'substantive_post_signature_attachments_outside_numbered_main_article_unit',
        'scope_reason':'The post-signature joint declarations include substantive investment and financial-services language. They are separate attachments, not the body of Article9; preserve them separately outside the main numbered-article cohort.',
        'full_removed_tail_text':tail,'substantive_attachment_text':tail[attachment.start():],
        'is_nonsemantic_noise':False,'retained_in_primary_fit':False,'retained_in_benchmark_fit':False})
    with (OUT/'attachment_scope_exclusions.jsonl').open('w') as f:
        for record in records:f.write(json.dumps(record,ensure_ascii=True)+'\n')
    normalization=json.loads((OUT/'normalization_summary.json').read_text())
    normalization['substantive_attachment_scope_exclusions']=2
    normalization['attachment_scope_audit']='attachment_scope_exclusions.jsonl'
    normalization['nonsemantic_noise_only_claim']=False
    extra_scope=' Two substantive post-signature attachments are separately preserved outside the numbered main-article unit; their exclusion is a legal-document scope decision, not nonsemantic-noise removal.'
    normalization['scope']=normalization['scope'].split(extra_scope)[0]+extra_scope
    write_json(OUT/'normalization_summary.json',normalization)

def final_corpus_audit(df, meta):
    write_attachment_scope_exclusions()
    assert len(df)==len(meta) and df.doc_id.tolist()==meta.doc_id.tolist()
    assert not df.doc_id.duplicated().any()
    assert df.year.between(1995,2025).all() and df.period.between(0,5).all()
    assert df.groupby('family_id').split.nunique().max()==1
    assert df.source_sha256.map(lambda x:bool(re.fullmatch('[0-9a-f]{64}',str(x)))).all()
    assert df.loc[df.eligible_primary,'raw_words'].min()>=40
    assert df.loc[df.eligible_primary,'model_tokens'].min()>=15
    excluded=df[df.excluded_incorporation_scope]
    assert len(excluded)==4 and set(excluded.article)=={'30.4','30.5','30.6','30.8'}
    assert not excluded.eligible_primary.any() and not excluded.eligible_benchmark.any()
    assert df.loc[df.case_label.ne(''),'case_label'].nunique()==5
    assert not df.source.str.contains('20150401_SADC|20170728_cellar|20180718_Comesa',regex=True).any()
    recovery={p.stem for p in (ROOT/'recovered_pages').glob('*.jsonl') if not p.stem.endswith('_detected_headings')}
    regime=[]
    for row in df.itertuples():
        if row.source_origin=='ToTA_structured_XML':tag='structured_ToTA_XML'
        elif row.source_origin=='held_maintext_PDFs':tag='held_native_PDF_font_audited'
        elif Path(row.source).stem in recovery:
            tag='recovered_native_geometry' if row.source.startswith('20230831_') else 'recovered_OCR'
        else:tag='new_native_PDF_font_geometry_allowlist'
        regime.append(tag)
    tab=pd.DataFrame({'regime':regime,'primary':df.eligible_primary,'benchmark':df.eligible_benchmark,'treaty_id':df.treaty_id})
    extraction=tab.groupby('regime').agg(raw_articles=('primary','size'),primary_articles=('primary','sum'),
        benchmark_articles=('benchmark','sum'),instruments=('treaty_id','nunique')).reset_index()
    extraction.to_csv(OUT/'source_extraction_summary.csv',index=False)
    scopes=pd.read_csv(OUT/'native_scope_audit.csv')
    gaps=scopes.loc[scopes.sequence_gaps.ne('{}'),['source','sequence_gaps']].to_dict('records')
    assert len(gaps)==2,gaps
    audit={'row_alignment_pass':True,'unique_doc_ids':True,'six_valid_periods':True,
        'family_split_disjoint':True,'complete_article_source_hashes':True,
        'primary_rule':'raw_words>=40 AND normalized_generic_stop_tokens>=15 AND !within_treaty_exact_duplicate AND !excluded_incorporation_scope AND full_vocab_tokens>=15',
        'benchmark_rule':'raw_words>=40 AND normalized_generic_stop_tokens>=15 AND !within_treaty_exact_duplicate AND !excluded_incorporation_scope; vocabulary/title-derived stop terms fit train families only',
        'source_extraction_counts':extraction.to_dict('records'),'new_source_heading_candidates_accepted':int(scopes.heading_count.sum()),
        'rejected_heading_candidates_new_sources':len(pd.read_csv(OUT/'rejected_article_heading_candidates.csv')),
        'documented_observed_heading_gaps':gaps,
        'QA_scope':'Structural and sequence audit; no independent human proofreading or gold-standard extraction accuracy measurement',
        'source_version_limit':'signing-event dates index supplied text snapshots; not every snapshot is certified verbatim as at signature',
        'CPTPP_excluded_not_incorporated_articles':excluded[['doc_id','article']].to_dict('records')}
    write_json(OUT/'pre_freeze_audit.json',audit)
    required=['corpus.py','upload/DATASET.zip','upload/agreements.zip',
        'v3_0/input/originals/DATASET_RTA_AFTER_2015.zip','v3_0/preflight/overlap_documents.csv',
        'v3_0/preflight/native_boundary_candidates.json','v3_0/sources/source_metadata_90.csv']
    required += ['v3_0/recovered_pages/'+name+'.jsonl' for name in sorted(recovery)]
    write_json(OUT/'reconstruction_inputs.json',{'required_files':required,
        'requirements':['numpy','pandas','scipy','scikit-learn','PyMuPDF','lxml'],
        'command_extract':'python corpus.py --root v3_0 prepare --stage extract',
        'command_freeze':'python corpus.py --root v3_0 prepare --stage freeze',
        'note':'Fresh extraction writes data.build; freeze requires an absent/empty data target. Immutable scope and recovered-page manifests are analytical inputs. Their original audit/recovery scripts may also be packaged for full source-pipeline provenance. No V1/V2 output files are required.'})

def prepare_main(argv):
    ap=argparse.ArgumentParser(prog='corpus.py prepare',description=PREPARE_DOC)
    ap.add_argument('--stage',choices=['extract','freeze','all'],default='all')
    args=ap.parse_args(argv)
    global OUT
    if args.stage in {'extract','all'}:
        if OUT.exists():
            for path in OUT.iterdir():
                if path.name=='parse_cache':continue
                if path.is_dir():shutil.rmtree(path)
                else:path.unlink()
        OUT.mkdir(parents=True,exist_ok=True)
        sources=read_inputs();boundaries=load_boundary_manifest()
        old,old_events,xmlaudit=read_tota(sources)
        held,held_events=read_held_megas(sources)
        new,new_events,heads,rejects,scopes=read_new(sources,boundaries)
        df=pd.DataFrame(old+held+new)
        assert not df.doc_id.duplicated().any(),df.loc[df.doc_id.duplicated(),'doc_id'].tolist()
        df['raw_words']=df.text.map(lambda s:len(raw_tokens(s)))
        df['exact_hash']=df.text.map(lambda s:sha(s.lower().encode()))
        df['duplicate_within_treaty']=df.duplicated(['treaty_id','exact_hash'])
        df['excluded_incorporation_scope']=df.treaty_id.eq('held_cptpp_2018')&df.article.astype(str).isin(['30.4','30.5','30.6','30.8'])
        df['primary_article_exclusion_reason']=np.where(df.excluded_incorporation_scope,'TPP_article_explicitly_not_incorporated_by_CPTPP_Article1','')
        df['source_text_version']='supplied_snapshot_version_not_independently_certified_as_at_signature'
        versions={'held_usmca_2018':'supplied_text_reflects_2019_amending_protocol',
            'held_eu_japan_2018':'2018_base_text_excludes_2024_digital_data_amendment',
            'held_afcfta_2018':'2018_core_agreement_protocols_excludes_2024_digital_trade_protocol',
            'held_cptpp_2018':'2018_core_plus_reproduced_TPP_chapters_not_suspension_consolidated',
            'held_rcep_2020':'supplied_2020_main_agreement_chapter_texts'}
        for tid,version in versions.items():df.loc[df.treaty_id.eq(tid),'source_text_version']=version
        df.loc[df.linked_new_source.eq('20190304_iacepa-full-text.xml'),'source_text_version']='source_footer_Last_Updated_2026_09_18_substantive_legal_change_not_established'
        df['period']=df.year.map(period)
        df['period_label']=df.period.map(dict(enumerate(PERIOD_LABELS)))
        
        df['group']='joint'
        df['case_label']=df.treaty_id.map({'held_rcep_2020':'RCEP','held_usmca_2018':'USMCA','held_eu_japan_2018':'EU-Japan EPA','held_cptpp_2018':'CPTPP','held_afcfta_2018':'AfCFTA core'}).fillna('')
        df['exclude_continuity']=df.is_continuity.astype(bool)
        df['exclude_accession']=df.is_accession.astype(bool)
        df['exclude_continuity_or_accession']=df.exclude_continuity|df.exclude_accession
        df['exclude_date_conflict']=df.date_conflict.astype(bool)
        mapping,links=family_crosswalk(df,sources);df['family_id']=df.treaty_id.map(mapping)
        df['split'],families=assign_split(df)
        sequences=[token_sequence(s) for s in df.text]
        df['normalized_tokens_pre_vocabulary']=[sum(t not in GENERIC_STOP for t in seq) for seq in sequences]
        df['eligible_pre_vocabulary']=(df.raw_words>=40)&(df.normalized_tokens_pre_vocabulary>=15)&~df.duplicate_within_treaty&~df.excluded_incorporation_scope
        
        
        df['eligible_benchmark']=df.eligible_pre_vocabulary
        fullstop=GENERIC_STOP|geographic_stop(df.loc[df.eligible_pre_vocabulary,'treaty_name'].unique())
        trainmask=df.eligible_benchmark&df.split.eq('train')
        benchstop=GENERIC_STOP|geographic_stop(df.loc[trainmask,'treaty_name'].unique())
        full,fullinfo=make_counts(df,sequences,'joint_full',df.eligible_pre_vocabulary.to_numpy(),fullstop)
        bench,benchinfo=make_counts(df,sequences,'benchmark',trainmask.to_numpy(),benchstop)
        df['model_tokens']=df.tokens_joint_full
        df['tokens_historical_full']=df.tokens_joint_full
        df['eligible_primary']=df.eligible_pre_vocabulary&(df.model_tokens>=15)
        df['eligible']=df.eligible_primary
        df['eligible_short_sensitivity']=(df.raw_words>=15)&(df.model_tokens>=5)&~df.duplicate_within_treaty&~df.excluded_incorporation_scope
        
        
        
        lightstop=(set(ENGLISH_STOP_WORDS)|geographic_stop(df.loc[df.eligible_pre_vocabulary,'treaty_name'].unique()))-{'not','no','without','shall','may','must'}
        light,lightinfo=make_counts(df,sequences,'joint_light_boilerplate',df.eligible_primary.to_numpy(),lightstop)
        df.to_json(OUT/'articles_all.jsonl',orient='records',lines=True,force_ascii=True)
        df.drop(columns=['text','source_pages']).to_csv(OUT/'metadata.csv',index=False)
        eventdf=pd.DataFrame(old_events+held_events+new_events)
        eventdf.to_csv(OUT/'event_manifest.csv',index=False)
        
        
        instrument=df.drop_duplicates('treaty_id').drop(columns=['text','source_pages'])
        instrument.to_csv(OUT/'instrument_manifest.csv',index=False)
        links.to_csv(OUT/'family_links.csv',index=False);families.to_csv(OUT/'family_split.csv',index=False)
        pd.DataFrame(xmlaudit).to_csv(OUT/'ToTA_source_audit.csv',index=False)
        pd.DataFrame(scopes).to_csv(OUT/'native_scope_audit.csv',index=False)
        pd.DataFrame(heads).to_csv(OUT/'article_heading_audit.csv',index=False)
        pd.DataFrame(rejects).to_csv(OUT/'rejected_article_heading_candidates.csv',index=False)
        df.groupby(['period','period_label','source_origin'],observed=True).agg(all_articles=('doc_id','size'),
            primary_articles=('eligible_primary','sum'),benchmark_articles=('eligible_benchmark','sum'),
            instruments=('treaty_id','nunique')).reset_index().to_csv(OUT/'cohort_by_period_source.csv',index=False)
        df.groupby(['treaty_id','treaty_name','year','instrument_type'],observed=True).agg(
            all_articles=('doc_id','size'),primary_articles=('eligible_primary','sum'),raw_words=('raw_words','sum'),
            model_tokens=('model_tokens','sum')).reset_index().to_csv(OUT/'instrument_article_counts.csv',index=False)
        write_json(OUT/'phrase_dictionary.json',PHRASES)
        write_normalization_audits(df)
        summary={'version':'3.0','normalization_ruleset':NORMALIZATION_RULESET,'row_count':len(df),'primary_articles':int(df.eligible_primary.sum()),
            'benchmark_articles_pre_vocabulary':int(df.eligible_benchmark.sum()),
            'primary_instruments':int(df.loc[df.eligible_primary,'treaty_id'].nunique()),
            'primary_families':int(df.loc[df.eligible_primary,'family_id'].nunique()),
            'short_sensitivity_articles':int(df.eligible_short_sensitivity.sum()),
            'periods':PERIOD_LABELS,'period_counts':df.loc[df.eligible_primary].period.value_counts().sort_index().to_dict(),
            'source_origin_counts':df.loc[df.eligible_primary].source_origin.value_counts().to_dict(),
            'instrument_type_counts':df.loc[df.eligible_primary].groupby('instrument_type').treaty_id.nunique().to_dict(),
            'split_family_counts':families.split.value_counts().to_dict(),
            'benchmark_split_articles':df.loc[df.eligible_benchmark].split.value_counts().to_dict(),
            'benchmark_post_pruning_lt15':df.loc[df.eligible_benchmark&df.tokens_benchmark.lt(15)].split.value_counts().to_dict(),
            'benchmark_post_pruning_zero':df.loc[df.eligible_benchmark&df.tokens_benchmark.eq(0)].split.value_counts().to_dict(),
            'date_conflict_instruments':df.loc[df.date_conflict,['treaty_id','event_date','event_date_original_ToTA']].drop_duplicates().to_dict('records'),
            'registry_only_new_sources':[s['source_xml'] for s in sources if s['registry_only']],
            'vocabularies':[fullinfo,benchinfo,lightinfo],
            'split_seed':SEED,'scope':'observed available English main-body clauses; no reconstructed legal consolidation',
            'archives':{str(p.relative_to(PROJECT)):sha(p.read_bytes()) for p in [OLD_ARCHIVE,NEW_ARCHIVE,PDF_ARCHIVE]}}
        write_json(OUT/'corpus_summary.json',summary)
        print(json.dumps(summary,indent=2),flush=True)
    if args.stage in {'freeze','all'}:
        
        
        target=ROOT/'data'
        if (target/'FINAL_FROZEN.json').exists():raise RuntimeError('Frozen V3 data already exists; write a new version instead')
        df=pd.read_json(OUT/'articles_all.jsonl',lines=True)
        meta=pd.read_csv(OUT/'metadata.csv')
        final_corpus_audit(df,meta)
        for name in ['joint_full','benchmark','joint_light_boilerplate']:
            x=sparse.load_npz(OUT/f'counts_{name}.npz');v=json.loads((OUT/f'vocabulary_{name}.json').read_text())
            assert x.shape==(len(df),len(v)),(name,x.shape,len(df),len(v))
        if (OUT/'parse_cache').exists():shutil.rmtree(OUT/'parse_cache')
        marker={'version':'3.0','row_count':len(df),'doc_id_sha256':sha('\n'.join(df.doc_id).encode()),
            'hashes':{p.name:sha(p.read_bytes()) for p in sorted(OUT.iterdir()) if p.is_file()}}
        write_json(OUT/'FINAL_FROZEN.json',marker)
        if target.exists():
            if any(target.iterdir()):raise RuntimeError('Nonempty data target; inspect before replacing')
            target.rmdir()
        OUT.rename(target)
        print('FINAL_FROZEN',target/'FINAL_FROZEN.json',flush=True)

SCAN_OUT=ROOT/'recovered_pages'
RECOVERY=ROOT/'input/recovery'
ARCHIVE=ROOT/'input/originals/DATASET_RTA_AFTER_2015.zip'
CONFIGS={
'20171214':dict(name='Indonesia–Chile Comprehensive Economic Partnership Agreement',method='tesseract_eng_psm3_200dpi',body_ranges=[[1,11],[25,25],[27,44],[91,100],[105,111],[115,115],[117,127],[131,131],[133,150]],blank_ranges=[[26,26],[132,132]],process_ranges=[[1,11],[25,44],[91,100],[105,111],[115,115],[117,127],[131,150]],annex_ranges=[[13,23],[45,90],[101,104],[113,113],[129,129]],boundary_evidence='Main chapters and annexes interspersed. Chapters 1–3 pp3–11; Ch4 pp25–44 including operational certification Rules1–19; Ch5–6 pp91–100; Ch7 pp105–111; Ch8 p115; Ch9–10 pp117–127; Ch11–14 pp131–150. Ch14 ends p150. Annex3 pp13–23; Annex4 pp45–90; Annex6 pp101–104; Annex7 p113; Annex10 p129. Other gaps are blank separator pages. Boundaries from XML heading sequence and targeted PDF visual review.'),
'20180517':dict(name='Turkey–Venezuela Trade Development Agreement',method='tesseract_eng_psm3_200dpi',body_ranges=[[2,12]],process_ranges=[[1,12]],annex_ranges=[[13,424]],boundary_evidence='PDF visual review: p12 contains Article30 Annexes, Article31 Entry into Force, witness/signature text and Done Ankara/Caracas17May2018. Page13 opens ANNEX I PREFERENTIAL TREATMENT SCHEDULES. Pages13–424 intentionally not OCRed.'),
'20190827':dict(name='Mozambique–Indonesia Preferential Trade Agreement',method='tesseract_eng_psm3_200dpi',body_ranges=[[1,10]],process_ranges=[[1,10]],annex_ranges=[],boundary_evidence='Ten-page source is agreement main text through final provisions and signatures. Article13–15 visible on p6. Referenced schedules are not a separate appended block in this PDF; all ten pages recovered.'),
'20230608':dict(name='CIS Agreement on free trade in services, establishment, activity and investments',method='tesseract_eng_psm3_200dpi',body_ranges=[[1,30]],process_ranges=[[1,38]],annex_ranges=[[31,38]],boundary_evidence='Visual/XML review: p29 finishes Article46 Duration and Withdrawal, DoneSochi8June2023 and signatures; p30 remaining signatures and Kazakhstan reservation on Article36. Page31 starts AnnexE Trade in Financial Services; AnnexF Specific Regulatory Provisions for Telecommunication Services starts at the bottom of p35 and continues pp36–38. Sector annexes pp31–38 recovered separately as supplementary_annex, not silently pooled with main agreement articles.'),
'20230831':dict(name='China–Nicaragua Free Trade Agreement',method='pymupdf_native',body_ranges=[[4,19],[26,37],[51,96],[100,106],[110,136],[141,183],[186,187]],process_ranges=[[1,187]],annex_ranges=[[20,25],[38,50],[97,99],[107,109],[137,140],[184,185]],boundary_evidence='Native text chapter/annex headings inspected. Cover/contents pp1–3; preamble begins p4; Ch1 p6; Ch2 p11; Annex2A–C pp20–25; Ch3 pp26–37; Annex3A–B pp38–50; Ch4–9 pp51–96; Annex9 pp97–99; Ch10 pp100–106; Annex10 pp107–109; Ch11 pp110–136; Annex11A–D pp137–140; Ch12–21 pp141–183; Annex21 pp184–185; Ch22 final provisions pp186–187. All187pages native-extracted with scope flags.')}
EN=set('the of and to in a for shall party parties article agreement on this is be or by with from that as an its at under are any not all which trade goods services tariff customs originating origin chapter annex schedule each may such into between other accordance import export products product'.split())
def inside(page,ranges):return any(a<=page<=b for a,b in ranges)
def pages(ranges):return [p for a,b in ranges for p in range(a,b+1)]
def stats(text):
 toks=re.findall('[A-Za-z]+',text.lower());n=len(toks)
 return dict(chars=len(text),nonspace_chars=len(re.sub(r'\s+','',text)),alpha_tokens=n,single_letter_fraction=sum(len(w)==1 for w in toks)/max(1,n),english_cue_fraction=sum(w in EN for w in toks)/max(1,n))
def atomic_json(path,data):
 tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2));tmp.replace(path)
def worker(args):
 key,pdfpath,page_number,keep_image=args;start=time.monotonic()
 cdir=SCAN_OUT/'cache'/key;cdir.mkdir(parents=True,exist_ok=True)
 target=cdir/f'page-{page_number:04d}.json'
 if target.exists():return key,page_number,json.loads(target.read_text()),True
 with fitz.open(pdfpath) as doc:pix=doc[page_number-1].get_pixmap(dpi=200,alpha=False)
 png=cdir/f'page-{page_number:04d}.png';pix.save(png)
 env=os.environ.copy();env['OMP_THREAD_LIMIT']='1';env['OMP_NUM_THREADS']='1'
 proc=subprocess.run(['tesseract',str(png),'stdout','-l','eng','--psm','3'],capture_output=True,text=True,env=env,check=True)
 record=dict(text=proc.stdout,ocr_seconds=round(time.monotonic()-start,4),tesseract_stderr=proc.stderr.strip(),**stats(proc.stdout))
 atomic_json(target,record)
 if keep_image:
  qa=SCAN_OUT/'qa';qa.mkdir(exist_ok=True);png.replace(qa/f'{key}_page-{page_number:04d}.png')
 else:png.unlink(missing_ok=True)
 return key,page_number,record,False

def run(selected,workers):
 SCAN_OUT.mkdir(parents=True,exist_ok=True);configs={};rows={};audit=[];start=time.monotonic()
 with zipfile.ZipFile(ARCHIVE) as archive:
  for key in selected:
   cfg=dict(CONFIGS[key]);pdf=next(RECOVERY.glob(key+'*.pdf'))
   digest=hashlib.sha256(pdf.read_bytes()).hexdigest();entry=next(n for n in archive.namelist() if Path(n).name==pdf.name)
   archived_digest=hashlib.sha256(archive.read(entry)).hexdigest()
   if digest!=archived_digest:raise ValueError('Extracted recovery PDF differs from original zip '+key)
   with fitz.open(pdf) as doc:count=len(doc)
   cfg.update(document_id=key,source_file=pdf.name,source_pdf_sha256=digest,original_zip_member=entry,original_zip_member_hash_verified=True,pdf_total_pages=count,main_body_end_page=max(b for a,b in cfg['body_ranges']),processed_page_count=len(pages(cfg['process_ranges'])),main_body_page_count=len(pages(cfg['body_ranges'])),pdfpath=str(pdf))
   configs[key]=cfg;rows[key]={}
 atomic_json(SCAN_OUT/'recovery_manifest.json',configs)
 def record(key,pn,partial):
  cfg=configs[key]
  scope='main_text' if inside(pn,cfg['body_ranges']) else ('supplementary_annex' if inside(pn,cfg['annex_ranges']) else ('blank_separator' if inside(pn,cfg.get('blank_ranges',[])) else 'front_matter'))
  base=dict(document_id=key,agreement_name=cfg['name'],source_file=cfg['source_file'],source_xml=Path(cfg['source_file']).with_suffix('.xml').name,source_pdf_sha256=cfg['source_pdf_sha256'],original_zip_member_hash_verified=True,page_number=pn,page_index=pn-1,pdf_total_pages=cfg['pdf_total_pages'],method=cfg['method'],scope=scope,main_body_end_page=cfg['main_body_end_page'],main_body_ranges=cfg['body_ranges'],boundary_evidence=cfg['boundary_evidence'])
  base.update(partial);base['quality_flag']='LOW_BODY_TEXT_REVIEW' if scope=='main_text' and base['alpha_tokens']<15 else ('FRAGMENTED_TEXT_REVIEW' if base['single_letter_fraction']>.2 and base['alpha_tokens']>100 else '')
  rows[key][pn]=base
 def write_doc(key,final=False):
  dest=SCAN_OUT/(key+'_'+Path(configs[key]['source_file']).stem[9:]+('.jsonl' if final else '.partial.jsonl'))
  tmp=dest.with_suffix(dest.suffix+'.tmp')
  with tmp.open('w') as f:
   for pn in sorted(rows[key]):f.write(json.dumps(rows[key][pn],ensure_ascii=True)+'\n')
  tmp.replace(dest)
  if final:dest.with_name(dest.name.replace('.jsonl','.partial.jsonl')).unlink(missing_ok=True)
  return dest
 
 for key,cfg in configs.items():
  if cfg['method']!='pymupdf_native':continue
  with fitz.open(cfg['pdfpath']) as doc:
   for pn in pages(cfg['process_ranges']):
    text=doc[pn-1].get_text(sort=False)
    record(key,pn,dict(text=text,**stats(text)))
  dest=write_doc(key,True);print('DOCUMENT_READY',key,str(dest),len(rows[key]),flush=True)
 
 tasks=[]
 todo={k:pages(c['process_ranges']) for k,c in configs.items() if c['method']!='pymupdf_native'}
 for j in range(max([len(v) for v in todo.values()] or [0])):
  for key,nums in todo.items():
   if j>=len(nums):continue
   pn=nums[j];keep=pn in {nums[0],configs[key]['main_body_end_page']}
   tasks.append((key,configs[key]['pdfpath'],pn,keep))
 with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
  futures=[pool.submit(worker,t) for t in tasks]
  for done,f in enumerate(concurrent.futures.as_completed(futures),1):
   key,pn,res,cached=f.result();record(key,pn,res)
   complete=len(rows[key])==configs[key]['processed_page_count']
   if complete:
    dest=write_doc(key,True);print('DOCUMENT_READY',key,str(dest),len(rows[key]),flush=True)
   elif len(rows[key])%5==0:write_doc(key)
   if done%10==0 or complete:print('PROGRESS',done,'/',len(tasks),'last',key,pn,'cached',cached,flush=True)
 for key,cfg in configs.items():
  docrows=[rows[key][pn] for pn in sorted(rows[key])];body=[r for r in docrows if r['scope']=='main_text']
  headings=[]
  for r in docrows:
   offset=0
   for line_number,line in enumerate(r['text'].splitlines(keepends=True),1):
    if re.match(r'^\s*(?:ARTICLE|Article|CHAPTER|Chapter|ANNEX|Annex|RULE|Rule)\b',line):headings.append(dict(document_id=key,page_number=r['page_number'],scope=r['scope'],line_number=line_number,char_offset=offset,line=line.strip()))
    offset+=len(line)
  audit.append({k:cfg[k] for k in ['document_id','name','source_file','source_pdf_sha256','pdf_total_pages','method','main_body_end_page','processed_page_count','main_body_page_count','boundary_evidence']}|dict(processed_chars=sum(r['chars'] for r in docrows),main_body_chars=sum(r['chars'] for r in body),low_text_main_pages=json.dumps([r['page_number'] for r in body if r['quality_flag']]),processed_page_numbers=json.dumps(sorted(rows[key])),main_body_ranges=json.dumps(cfg['body_ranges']),annex_ranges=json.dumps(cfg['annex_ranges'])))
  with (SCAN_OUT/f'{key}_detected_headings.jsonl').open('w') as f:
   for h in headings:f.write(json.dumps(h,ensure_ascii=True)+'\n')
 with (SCAN_OUT/'recovery_audit.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(audit[0]));w.writeheader();w.writerows(audit)
 atomic_json(SCAN_OUT/'recovery_run.json',dict(elapsed_seconds=round(time.monotonic()-start,3),workers=workers,ocr_render_dpi=200,ocr_language='eng',ocr_psm=3,omp_thread_limit=1,selected=selected,all_selected_complete=True,manual_review='Source/render/OCR inspection; no independent human proofreading',tesseract_version=subprocess.check_output(['tesseract','--version'],text=True,stderr=subprocess.STDOUT)))
 print('ALL_RECOVERY_COMPLETE',round(time.monotonic()-start,2),'seconds',flush=True)

def recover_main(argv):
 ap=argparse.ArgumentParser(prog='corpus.py recover-scans');ap.add_argument('--documents',nargs='+',default=list(CONFIGS));ap.add_argument('--workers',type=int,default=4);a=ap.parse_args(argv)
 if not 1<=a.workers<=4:raise SystemExit('workers must be1..4')
 run(a.documents,a.workers)

VAL_OUT=ROOT/'results/validation'
REPS=2000
PLAN=ROOT/'editorial/analysis_plan_v3.json'
INPUTS=ROOT/'sources/validation_inputs'

def sha_file(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def dump(name,value):
    VAL_OUT.mkdir(parents=True,exist_ok=True)
    (VAL_OUT/name).write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n')

def asbool(s):
    if s.dtype==bool:return s.to_numpy()
    return s.fillna(False).astype(str).str.lower().isin(['true','1','yes']).to_numpy()

def load(require_frozen=True):
    p=ROOT/'data/FINAL_FROZEN.json'
    if require_frozen and not p.exists():raise ValueError('Wait for FINAL_FROZEN.json; no validation against a changing corpus')
    d=pd.read_csv(ROOT/'data/metadata.csv',low_memory=False)
    x=sparse.load_npz(ROOT/'data/counts_benchmark.npz').tocsr()
    counts_digest=sha_file(ROOT/'data/counts_benchmark.npz')
    if require_frozen:
        marker=json.loads(p.read_text());recorded=marker.get('hashes',marker.get('files',{}))
        for name in ['metadata.csv','counts_benchmark.npz','vocabulary_benchmark.json']:
            expected=recorded[name];expected=expected.get('sha256') if isinstance(expected,dict) else expected
            current=counts_digest if name=='counts_benchmark.npz' else sha_file(ROOT/'data'/name)
            if current!=expected:raise ValueError('Frozen core input changed: '+name)
    if len(d)!=x.shape[0] or not d.doc_id.is_unique:raise ValueError('Metadata/count rows or unique doc IDs invalid')
    for c in ['eligible_benchmark','eligible_primary','excluded_incorporation_scope','family_id','treaty_id','split','period']:
        if c not in d:raise ValueError('Missing required metadata column '+c)
    return d,x,asbool(d.eligible_benchmark)

def cohort(d,mask):
    z=d.loc[mask]
    return {'articles':len(z),'treaties':int(z.treaty_id.nunique()),'families':int(z.family_id.nunique())}

def frozen_hashes():
    p=ROOT/'data/FINAL_FROZEN.json'
    if not p.exists():return {},False
    j=json.loads(p.read_text());checks={}
    for name,item in j.get('files',j.get('hashes',{})).items():
        expected=item.get('sha256') if isinstance(item,dict) else item
        path=ROOT/'data'/name
        if not path.exists():path=ROOT/name
        checks[name]=path.exists() and sha_file(path)==expected
    return checks,bool(checks) and all(checks.values())

def input_copy_hashes():
    manifest=json.loads((INPUTS/'input_manifest.json').read_text())
    checks={r['packaged_filename']:sha_file(INPUTS/r['packaged_filename'])==r['sha256'] for r in manifest['files']}
    if not all(checks.values()):raise ValueError('Immutable packaged validation input changed')
    return checks

def audit(expected_models=None):
    d,x,e=load()
    checks,unchanged=frozen_hashes()
    primary=asbool(d.eligible_primary)
    json_ids=[]
    with (ROOT/'data/articles_all.jsonl').open() as stream:
        for line in stream:json_ids.append(json.loads(line)['doc_id'])
    json_row_match=json_ids==d.doc_id.astype(str).tolist()
    packaged_checks=input_copy_hashes()
    corpus_summary=json.loads((ROOT/'data/corpus_summary.json').read_text())
    archive_checks={name:sha_file(ROOT.parent/name)==expected for name,expected in corpus_summary.get('archives',{}).items() if (ROOT.parent/name).exists()}
    active=d.loc[e]
    fs=active.groupby('family_id').split.nunique()
    ts=active.groupby('treaty_id').split.nunique()
    rowcheck='row_index' not in d or np.array_equal(d.row_index.to_numpy(),np.arange(len(d)))
    values=np.asarray(x.sum(1)).ravel()
    vv=json.loads((ROOT/'data/vocabulary_benchmark.json').read_text())
    vocabsize=len(vv.get('vocabulary',vv)) if isinstance(vv,dict) else len(vv)
    matrices={}
    for space in ['joint_full','benchmark','joint_light_boilerplate']:
        xx=sparse.load_npz(ROOT/'data'/('counts_'+space+'.npz')).tocsr()
        vocabulary=json.loads((ROOT/'data'/('vocabulary_'+space+'.json')).read_text())
        matrices[space]={'shape':list(xx.shape),'matches_rows_vocabulary':xx.shape==(len(d),len(vocabulary)),
            'nonnegative_integer_finite':bool(np.isfinite(xx.data).all() and (xx.data>=0).all() and np.allclose(xx.data,np.round(xx.data)))}
    inc=asbool(d.excluded_incorporation_scope)
    expected_inc=d.treaty_id.eq('held_cptpp_2018').to_numpy()&d.article.astype(str).isin(['30.4','30.5','30.6','30.8']).to_numpy()
    pre=(d.raw_words.to_numpy()>=40)&(d.normalized_tokens_pre_vocabulary.to_numpy()>=15)&~asbool(d.duplicate_within_treaty)&~inc
    primary_rule=pre&(d.tokens_joint_full.to_numpy()>=15)
    
    
    sourcecols=[c for c in ['source','source_file','source_xml','filename'] if c in d]
    late=np.zeros(len(d),bool)
    for col in sourcecols:
        late|=d[col].fillna('').astype(str).str.contains(
            '20150401_SADC|20180718_Comesa|20170728_cellar',regex=True).to_numpy()
    source_gate=not bool(np.any(primary&late))
    events=pd.read_csv(ROOT/'data/event_manifest.csv',low_memory=False)
    old_event_rows=[]
    for prefix,expected in [('20150401_SADC','2015-04-01'),('20180718_Comesa','2018-07-18'),('20170728_cellar','2017-07-28')]:
        ev=events.loc[events.source.fillna('').astype(str).str.contains(prefix,regex=False)]
        ok=len(ev)==1 and str(ev.iloc[0].event_date)==expected and bool(asbool(ev.registry_only)[0])
        if ok:ok=str(ev.iloc[0].primary_exclusion_reason)=='old_parent_body_supplied_for_new_accession_event'
        old_event_rows.append({'source_prefix':prefix,'event_date_preserved':expected,
            'registry_only_and_excluded_from_new_clauses':bool(ok)})
    parent_dates_ok=True
    for tid,year in [('tota_41',1996),('tota_332',2009)]:
        if tid in set(d.treaty_id):parent_dates_ok &= bool(d.loc[d.treaty_id.eq(tid),'year'].eq(year).all())
    modelrows=[];nonfinal=[]
    active_outputs=list((ROOT/'model/runs').glob('*_outputs.npz'))+list((ROOT/'results/baselines').glob('*_outputs.npz'))
    for p in sorted(active_outputs):
        if '_epoch' in p.name:continue
        stem=p.name[:-len('_outputs.npz')]
        modelmeta=p.with_name(stem+'_metadata.json');ldamarker=p.with_name(stem+'_COMPLETE.json')
        complete=False
        if modelmeta.exists():complete=json.loads(modelmeta.read_text()).get('status') in {'complete','completed'}
        elif ldamarker.exists():complete=bool(json.loads(ldamarker.read_text()).get('completed'))
        if not complete:
            nonfinal.append(str(p.relative_to(ROOT)));continue
        with np.load(p,allow_pickle=False) as z:
            if 'theta' not in z or 'doc_ids' not in z:continue
            ids=np.array_equal(z['doc_ids'].astype(str),d.doc_id.to_numpy(str))
            th=z['theta'];b=z['beta'] if 'beta' in z else None
            configpath=modelmeta if modelmeta.exists() else p.with_name(stem+'_config.json')
            config=json.loads(configpath.read_text())
            expected_eligible=e if config.get('mode')=='benchmark' else primary
            expected_fit=expected_eligible&d.split.eq('train').to_numpy() if config.get('mode')=='benchmark' else expected_eligible
            fit_ok='fit_mask' in z and np.array_equal(z['fit_mask'],expected_fit)
            eligible_ok='eligible_mask' in z and np.array_equal(z['eligible_mask'],expected_eligible)
            period_ok='period_index' not in z or np.array_equal(z['period_index'],d.period.to_numpy(int))
            dimensions=th.shape==(len(d),config['k']) and b is not None and b.shape[-2]==config['k']
            provenance_ok=config.get('metadata_sha256')==sha_file(ROOT/'data/metadata.csv')
            for digest,namekey in [('counts_sha256','counts_file'),('vocabulary_sha256','vocabulary_file')]:
                file=ROOT/'data'/Path(config.get(namekey,'MISSING')).name
                provenance_ok &= file.exists() and config.get(digest)==sha_file(file)
            marker_digest=config.get('freeze_marker_sha256',config.get('frozen_manifest_sha256'))
            provenance_ok &= marker_digest==sha_file(ROOT/'data/FINAL_FROZEN.json')
            modelrows.append({'file':str(p.relative_to(ROOT)),'aligned':bool(ids),
                'theta_normalized':bool(np.isfinite(th).all() and np.allclose(th.sum(-1),1,atol=1e-5)),
                'beta_normalized':None if b is None else bool(np.isfinite(b).all() and np.allclose(b.sum(-1),1,atol=1e-5)),
                'fit_mask_matches_declared_branch':bool(fit_ok),'eligible_mask_matches_declared_branch':bool(eligible_ok),
                'period_index_aligned':bool(period_ok),'model_dimensions_match_configuration':bool(dimensions),
                'configuration_frozen_input_hashes_match':bool(provenance_ok)})
    gates={'unique_rows_and_doc_ids':bool(rowcheck),
        'article_JSON_and_metadata_row_order_identical':json_row_match,
        'immutable_packaged_validation_inputs_unchanged':all(packaged_checks.values()),
        'all_available_original_archives_unchanged':all(archive_checks.values()),
        'frozen_files_unchanged':unchanged,'benchmark_vocab_dimension':vocabsize==x.shape[1],
        'all_matrix_dimensions_and_counts_valid':all(r['matches_rows_vocabulary'] and r['nonnegative_integer_finite'] for r in matrices.values()),
        'benchmark_mask_matches_pre_vocabulary_40words_15tokens_rule':bool(np.array_equal(e,pre)),
        'primary_mask_matches_additional_15_full_vocabulary_tokens_rule':bool(np.array_equal(primary,primary_rule)),
        'CPTPP_nonincorporated_TPP_articles_retained_raw_excluded_from_both_masks':bool(expected_inc.sum()==4 and np.array_equal(inc,expected_inc) and not np.any(inc&(e|primary))),
        'benchmark_counts_nonnegative_integer':bool(np.isfinite(x.data).all() and (x.data>=0).all() and np.allclose(x.data,np.round(x.data))),
        'benchmark_split_values':set(active.split).issubset({'train','validation','test'}),
        'benchmark_family_disjoint':bool((fs==1).all()),'benchmark_treaty_disjoint':bool((ts==1).all()),
        'six_bins_and_training_support':set(active.period)==set(range(6)) and set(active.loc[active.split.eq('train'),'period'])==set(range(6)),
        'nonzero_benchmark_training_articles':bool((values[e&d.split.eq('train').to_numpy()]>0).all()),
        'late_event_old_parent_bodies_not_primary_new_clauses':source_gate,
        'three_old_parent_event_records_preserved_registry_only':all(r['registry_only_and_excluded_from_new_clauses'] for r in old_event_rows),
        'older_parent_treaty_dates_unchanged':parent_dates_ok,
        'completed_models_row_aligned':all(r['aligned'] for r in modelrows),
        'completed_models_probabilities_normalized':all(r['theta_normalized'] and r['beta_normalized'] is not False for r in modelrows),
        'completed_models_masks_and_dimensions_match_configuration':all(r['fit_mask_matches_declared_branch'] and r['eligible_mask_matches_declared_branch'] and r['period_index_aligned'] and r['model_dimensions_match_configuration'] for r in modelrows),
        'completed_models_match_current_frozen_input_hashes':all(r['configuration_frozen_input_hashes_match'] for r in modelrows)}
    if expected_models is not None:gates['expected_completed_model_count']=len(modelrows)==expected_models
    result={'analysis':'V3 computational integrity; not human validation',
        'plan_sha256':sha_file(PLAN),'all_core_checks_pass':all(gates.values()),'checks':gates,
        'validation_code_sha256':sha_file(Path(__file__)),
        'plan_amendment_sha256':{p.name:sha_file(p) for p in sorted(VAL_OUT.glob('analysis_plan_amendment_*.json'))},
        'all_rows':len(d),'primary':cohort(d,primary),'benchmark':cohort(d,e),
        'benchmark_by_split':{s:cohort(d,e&d.split.eq(s).to_numpy()) for s in ['train','validation','test']},
        'benchmark_zero_token_articles':int(np.sum(e&(values==0))),
        'late_event_parent_body_rows_present':int(late.sum()),
        'late_event_parent_body_rows_in_primary':int((late&primary).sum()),
        'parent_body_event_registry_audit':old_event_rows,
        'matrix_audit':matrices,
        'excluded_incorporation_scope_raw_articles':int(inc.sum()),
        'immutable_packaged_input_hash_checks':packaged_checks,
        'optional_original_archive_hash_checks':archive_checks,
        'original_archive_files_recorded':len(corpus_summary.get('archives',{})),
        'frozen_file_hash_checks':checks,'completed_model_outputs_checked':modelrows,'expected_completed_models':expected_models,
        'available_nonfinal_outputs_not_counted_as_completed':nonfinal}
    dump('integrity_report_v3.json',result)
    dump('environment.json',{'python':platform.python_version(),'numpy':np.__version__,
        'scipy':scipy.__version__,'scikit_learn':sklearn.__version__,'joblib':joblib.__version__,
        'platform':platform.platform(),'implementation':'CPU NumPy DETM and sklearn LDA/Ridge; author PyTorch runtime not executed'})
    if not result['all_core_checks_pass']:raise ValueError('Integrity gate failed; see integrity_report_v3.json')
    return result

def halves():
    d,x,e=load();frozen,ok=frozen_hashes()
    if not ok:raise ValueError('Frozen file hash mismatch')
    obs=x.copy();obs.data=np.random.default_rng(SEED).binomial(x.data.astype(np.int64),.5).astype(float)
    obs.eliminate_zeros();held=x-obs;held.eliminate_zeros()
    on=np.asarray(obs.sum(1)).ravel();hn=np.asarray(held.sum(1)).ravel()
    valid=(on>0)&(hn>0)
    VAL_OUT.mkdir(parents=True,exist_ok=True)
    sparse.save_npz(VAL_OUT/'completion_observed.npz',obs)
    sparse.save_npz(VAL_OUT/'completion_heldout.npz',held)
    row=d[['doc_id','treaty_id','family_id','split','period']].copy()
    row['eligible_benchmark']=e;row['observed_tokens']=on;row['heldout_tokens']=hn;row['nonempty_halves']=valid
    row.to_csv(VAL_OUT/'completion_halves_rows.csv',index=False)
    result={'seed':SEED,'split_method':'Binomial count per frozen CSR nonzero in full row order; no resampling',
        'counts_sha256':sha_file(ROOT/'data/counts_benchmark.npz'),
        'metadata_sha256':sha_file(ROOT/'data/metadata.csv'),
        'vocabulary_sha256':sha_file(ROOT/'data/vocabulary_benchmark.json'),
        'observed_sha256':sha_file(VAL_OUT/'completion_observed.npz'),'heldout_sha256':sha_file(VAL_OUT/'completion_heldout.npz'),
        'rows_sha256':sha_file(VAL_OUT/'completion_halves_rows.csv'),
        'valid_by_split':{s:cohort(d,e&valid&d.split.eq(s).to_numpy()) for s in ['train','validation','test']},
        'invalid_by_split':{s:cohort(d,e&~valid&d.split.eq(s).to_numpy()) for s in ['train','validation','test']}}
    dump('completion_halves_manifest.json',result);return result

def get_halves():
    p=VAL_OUT/'completion_halves_manifest.json'
    if not p.exists():halves()
    j=json.loads(p.read_text())
    for file,key in [('completion_observed.npz','observed_sha256'),('completion_heldout.npz','heldout_sha256')]:
        if sha_file(VAL_OUT/file)!=j[key]:raise ValueError('Saved half hash changed')
    if sha_file(ROOT/'data/counts_benchmark.npz')!=j['counts_sha256']:raise ValueError('Counts changed after halves')
    if sha_file(ROOT/'data/metadata.csv')!=j['metadata_sha256']:raise ValueError('Metadata changed after halves')
    if sha_file(ROOT/'data/vocabulary_benchmark.json')!=j['vocabulary_sha256']:raise ValueError('Vocabulary changed after halves')
    return sparse.load_npz(VAL_OUT/'completion_observed.npz').tocsr(),sparse.load_npz(VAL_OUT/'completion_heldout.npz').tocsr(),j

def similarity():
    d,x,e=load();tr=e&d.split.eq('train').to_numpy();te=e&d.split.eq('test').to_numpy()
    train,test=np.flatnonzero(tr),np.flatnonzero(te)
    tf=TfidfTransformer().fit(x[train]);tx=tf.transform(x[train]);qx=tf.transform(x[test])
    nn=NearestNeighbors(n_neighbors=1,algorithm='brute',metric='cosine',n_jobs=1).fit(tx)
    scores=[];neighbors=[]
    for start in range(0,len(test),256):
        ds,ix=nn.kneighbors(qx[start:start+256]);scores.extend(1-ds[:,0]);neighbors.extend(ix[:,0])
    nearest=train[np.array(neighbors,int)];scores=np.clip(scores,0,1)
    cols=[c for c in ['doc_id','treaty_id','family_id','treaty_name','year','period','chapter','article'] if c in d]
    z=d.iloc[test][cols].reset_index(drop=True);z['row_index']=test
    z['max_train_tfidf_cosine']=scores;z['near_duplicate_ge_0_95']=scores>=.95
    for c in ['doc_id','treaty_id','family_id']:z['nearest_train_'+c]=d.iloc[nearest][c].to_numpy()
    z.to_csv(VAL_OUT/'test_similarity_audit.csv',index=False)
    z.loc[~z.near_duplicate_ge_0_95].to_csv(VAL_OUT/'nonduplicate_test_cohort.csv',index=False)
    result={'analysis':'V3 training-only TF-IDF lexical audit','threshold':.95,
        'train':cohort(d,tr),'test':cohort(d,te),
        'near_duplicate_articles':int((scores>=.95).sum()),
        'near_duplicate_fraction':float(np.mean(scores>=.95)),
        'nonduplicate':cohort(d,np.isin(np.arange(len(d)),test[scores<.95])),
        'counts_sha256':sha_file(ROOT/'data/counts_benchmark.npz'),
        'interpretation':'Diagnostic lexical similarity, not a legal copying determination; no threshold tuning'}
    dump('similarity_summary.json',result);return result

def bootstrap_difference(values,families):
    values=np.asarray(values,float);families=np.asarray(families,str)
    if not len(values):return None
    rng=np.random.default_rng(SEED)
    treaty=np.mean(values[rng.integers(len(values),size=(REPS,len(values)))],axis=1)
    unique=np.unique(families);group=[values[families==f] for f in unique]
    sums=np.array([g.sum() for g in group]);nums=np.array([len(g) for g in group])
    rng=np.random.default_rng(SEED);ii=rng.integers(len(group),size=(REPS,len(group)))
    family=sums[ii].sum(1)/nums[ii].sum(1)
    return {'difference':float(values.mean()),'paired_treaty_95_CI':np.quantile(treaty,[.025,.975]).tolist(),
        'paired_family_cluster_95_CI':np.quantile(family,[.025,.975]).tolist(),
        'test_treaties':len(values),'test_families':len(unique),'replicates':REPS,'seed':SEED,
        'conditioning':'Fixed fitted representations/model parameters and selected regression settings'}

def token_nll(held,theta,beta,times):
    nll=np.full(held.shape[0],np.nan);den=np.asarray(held.sum(1)).ravel()
    for t in np.unique(times):
        ix=np.flatnonzero(times==t);b=beta[t] if beta.ndim==3 else beta
        for start in range(0,len(ix),512):
            rows=ix[start:start+512];h=held[rows].tocoo()
            probability=np.sum(theta[rows][h.row]*b[:,h.col].T,axis=1)
            loss=np.bincount(h.row,weights=-h.data*np.log(np.clip(probability,1e-12,1)),minlength=len(rows))
            nll[rows]=np.divide(loss,den[rows],out=np.full(len(rows),np.nan),where=den[rows]>0)
    return nll

def read_detm(prefix,d,e):
    prefix=Path(prefix).resolve();cfg=json.loads(Path(str(prefix)+'_metadata.json').read_text())
    if cfg.get('mode')!='benchmark' or cfg.get('k')!=16:raise ValueError('Must use K16 train-only benchmark DETM')
    if cfg.get('status') not in {'complete','completed'} or cfg.get('epoch_completed')!=150 or cfg.get('n_periods')!=6:
        raise ValueError('Completed fixed150epoch six-period model required; do not score a running checkpoint')
    fit=e&d.split.eq('train').to_numpy()
    if cfg.get('fit_documents')!=int(fit.sum()):raise ValueError('DETM training mask size mismatch')
    for key,name in [('metadata_sha256','metadata.csv'),('counts_sha256','counts_benchmark.npz'),('vocabulary_sha256','vocabulary_benchmark.json'),('freeze_marker_sha256','FINAL_FROZEN.json')]:
        if cfg.get(key)!=sha_file(ROOT/'data'/name):raise ValueError('DETM frozen input provenance mismatch: '+key)
    output=np.load(str(prefix)+'_outputs.npz')
    if not np.array_equal(output['doc_ids'].astype(str),d.doc_id.to_numpy(str)):raise ValueError('DETM doc ID alignment failure')
    if int(output['epoch'])!=150 or not np.array_equal(output['fit_mask'],fit) or not np.array_equal(output['eligible_mask'],e):
        raise ValueError('DETM output fit/eligible masks or epoch differ from declared benchmark')
    from detm import DETM
    model=DETM(cfg['vocab'],cfg['k'],T=6,L=cfg['embedding'],H=cfg['hidden'],R=cfg['eta_hidden'],delta=cfg['delta'],seed=cfg['seed'])
    model.load(str(prefix)+'_parameters.npz')
    aggregate=np.load(str(prefix)+'_parameters.npz')['rnn_input']
    x=sparse.load_npz(ROOT/'data/counts_benchmark.npz').tocsr()
    independent_aggregate=np.array([np.asarray(x[fit&d.period.eq(t).to_numpy()].sum(0)).ravel() for t in range(6)],float)
    independent_aggregate/=np.maximum(independent_aggregate.sum(1,keepdims=True),1.)
    if not np.allclose(aggregate,independent_aggregate,rtol=0,atol=1e-12):
        raise ValueError('Saved RNN period input is not the independently recomputed training-only aggregate')
    return model,aggregate,cfg,output

def completion(detm_prefix,lda_model):
    d,x,e=load();obs,held,manifest=get_halves();valid=(np.asarray(obs.sum(1)).ravel()>0)&(np.asarray(held.sum(1)).ravel()>0)
    m,agg,cfg,outputs=read_detm(detm_prefix,d,e)
    times=d.period.fillna(0).to_numpy(int)
    theta,beta,_=m.predict(obs,times,agg)
    lda=joblib.load(lda_model)
    if lda.components_.shape!=(16,x.shape[1]):raise ValueError('LDA K/vocabulary dimension mismatch')
    configpath=Path(lda_model).with_suffix('').with_name(Path(lda_model).stem+'_config.json')
    lcfg=json.loads(configpath.read_text())
    completepath=Path(lda_model).with_name(Path(lda_model).stem+'_COMPLETE.json')
    if not completepath.exists():raise ValueError('Wait for completed LDA marker')
    lcomplete=json.loads(completepath.read_text())
    if not lcomplete.get('completed') or lcomplete.get('model_sha256')!=sha_file(lda_model) or lcomplete.get('config_sha256')!=sha_file(configpath):
        raise ValueError('LDA completed marker/provenance mismatch')
    if lcfg.get('mode')!='benchmark' or lcfg.get('fit_documents')!=int(np.sum(e&d.split.eq('train').to_numpy())):
        raise ValueError('LDA must be the declared train-only benchmark fit')
    for key,name in [('metadata_sha256','metadata.csv'),('counts_sha256','counts_benchmark.npz'),('vocabulary_sha256','vocabulary_benchmark.json'),('frozen_manifest_sha256','FINAL_FROZEN.json')]:
        if lcfg.get(key)!=sha_file(ROOT/'data'/name):raise ValueError('LDA frozen input provenance mismatch: '+key)
    lout=np.load(Path(lda_model).with_name(Path(lda_model).stem+'_outputs.npz'))
    if not np.array_equal(lout['doc_ids'].astype(str),d.doc_id.to_numpy(str)) or not np.array_equal(lout['fit_mask'],e&d.split.eq('train').to_numpy()):
        raise ValueError('LDA output rows or fit mask differ from declared benchmark')
    ltheta=lda.transform(obs);lbeta=lda.components_/lda.components_.sum(1,keepdims=True)
    dn=token_nll(held,theta,beta,times);ln=token_nll(held,ltheta,lbeta,times)
    hn=np.asarray(held.sum(1)).ravel();cols=['doc_id','treaty_id','family_id','split','period']
    a=d[cols].copy();a['eligible_benchmark']=e;a['nonempty_halves']=valid;a['heldout_tokens']=hn
    a['DETM_nll']=dn;a['LDA_nll']=ln
    if not (VAL_OUT/'test_similarity_audit.csv').exists():similarity()
    ss=pd.read_csv(VAL_OUT/'test_similarity_audit.csv');bad=set(ss.loc[asbool(ss.near_duplicate_ge_0_95),'doc_id'])
    a['near_duplicate']=a.doc_id.isin(bad)
    a.to_csv(VAL_OUT/'completion_article_scores.csv',index=False)
    rows=[];contrasts={};treatyrows=[]
    for group,extra in [('all_test',np.ones(len(d),bool)),('exclude_near_duplicates',~a.near_duplicate.to_numpy())]:
        mask=e&valid&d.split.eq('test').to_numpy()&extra
        z=a.loc[mask].copy()
        if not np.isfinite(z[['DETM_nll','LDA_nll']]).all().all():raise ValueError('Non-finite paired completion score')
        g=z.groupby('treaty_id',sort=True)
        t=g[['family_id']].first();t[['DETM_nll','LDA_nll']]=g[['DETM_nll','LDA_nll']].mean()
        t['articles']=g.size();t['heldout_tokens']=g.heldout_tokens.sum();t['cohort']=group
        for name in ['DETM','LDA']:
            z[name+'_loss']=z[name+'_nll']*z.heldout_tokens
            t[name+'_token_pooled_nll']=z.groupby('treaty_id')[name+'_loss'].sum()/t.heldout_tokens
            rows.append({'cohort':group,'model':name,**cohort(d,mask),
                'heldout_tokens':float(z.heldout_tokens.sum()),'treaty_macro_article_NLL':float(t[name+'_nll'].mean()),
                'treaty_macro_token_pooled_NLL':float(t[name+'_token_pooled_nll'].mean()),
                'article_macro_NLL':float(z[name+'_nll'].mean())})
        contrasts[group]=bootstrap_difference(t.DETM_nll-t.LDA_nll,t.family_id)
        treatyrows.append(t.reset_index())
    pd.DataFrame(rows).to_csv(VAL_OUT/'completion_comparison.csv',index=False)
    pd.concat(treatyrows).to_csv(VAL_OUT/'completion_treaty_scores.csv',index=False)
    result={'analysis':'V3 independent common-half variational-mean-transform plug-in completion NLL',
        'difference_direction':'DETM minus LDA; negative favors DETM for these configurations',
        'aggregation':'equal article mean within treaty, then equal treaty mean',
        'halves_manifest':manifest,'probability_floor':1e-12,
        'DETM_model_metadata_sha256':sha_file(str(detm_prefix)+'_metadata.json'),
        'LDA_joblib_sha256':sha_file(lda_model),'contrasts':contrasts}
    dump('completion_paired_contrasts.json',result);return result

def period_scores():
    load();get_halves()
    a=pd.read_csv(VAL_OUT/'completion_article_scores.csv',low_memory=False)
    test=asbool(a.eligible_benchmark)&asbool(a.nonempty_halves)&a.split.eq('test').to_numpy()
    rows=[];contrasts={};weighting=[]
    for group,mask in [('all_test',test),('exclude_near_duplicates',test&~asbool(a.near_duplicate))]:
        z=a.loc[mask].copy();allg=z.groupby('treaty_id')
        for model in ['DETM','LDA']:
            col=model+'_nll';loss=z[col]*z.heldout_tokens
            per_treaty_loss=loss.groupby(z.treaty_id).sum()/allg.heldout_tokens.sum()
            weighting.append({'cohort':group,'model':model,
                'treaty_macro_article_NLL':float(allg[col].mean().mean()),
                'treaty_macro_token_pooled_NLL':float(per_treaty_loss.mean()),
                'article_macro_NLL':float(z[col].mean()),
                'pooled_token_NLL':float(loss.sum()/z.heldout_tokens.sum())})
        for period,pz in z.groupby('period',sort=True):
            g=pz.groupby('treaty_id');t=g[['family_id']].first();t[['DETM_nll','LDA_nll']]=g[['DETM_nll','LDA_nll']].mean()
            for model in ['DETM','LDA']:
                rows.append({'cohort':group,'period':int(period),'model':model,
                    'articles':len(pz),'treaties':len(t),'families':t.family_id.nunique(),
                    'heldout_tokens':float(pz.heldout_tokens.sum()),
                    'treaty_macro_article_NLL':float(t[model+'_nll'].mean())})
            contrasts[group+'_period_'+str(int(period))]=bootstrap_difference(t.DETM_nll-t.LDA_nll,t.family_id)
    pd.DataFrame(rows).to_csv(VAL_OUT/'completion_by_period.csv',index=False)
    pd.DataFrame(weighting).to_csv(VAL_OUT/'completion_weighting_points.csv',index=False)
    result={'analysis':'Preplanned supporting per-period conditional completion diagnostics; no future prediction or new fit',
        'source_article_scores_sha256':sha_file(VAL_OUT/'completion_article_scores.csv'),
        'point_aggregation':'Article means within instrument, then instrument equal means',
        'contrasts':contrasts,'interpretation':'All periods reported; comparisons conditional on observed corpus and fixed fits.'}
    dump('completion_by_period_contrasts.json',result);return result

def preserve_crosswalk():
    input_copy_hashes()
    files=[('desta_matches_original.csv','desta_matches_preserved.csv'),
           ('desta_unmatched_original.csv','desta_unmatched_preserved.csv'),
           ('desta_retrieval_provenance_original.json','desta_retrieval_provenance_preserved.json')]
    provenance=[]
    for src,dst in files:
        path=INPUTS/src;shutil.copyfile(path,VAL_OUT/dst)
        provenance.append({'packaged_source':str(path.relative_to(ROOT)),'copy':dst,'sha256':sha_file(path)})
    dump('desta_crosswalk_provenance.json',{'files':provenance,'no_new_fuzzy_depth_linkage':True})

def external(detm_prefix):
    d,x,e=load();preserve_crosswalk();m,agg,cfg,outputs=read_detm(detm_prefix,d,e)
    
    
    
    theta=outputs['theta'];cols=[f'T{i+1:02d}' for i in range(16)]
    sourcecols=['source_sha256','source_origin','event_date']
    if not set(sourcecols).issubset(d):raise ValueError('DESTA version audit requires original source hashes and origins')
    z=d.loc[e,['treaty_id','family_id','treaty_name','year','split']+sourcecols].copy()
    z[cols]=theta[e];z['retained_tokens']=np.asarray(x[e].sum(1)).ravel()
    g=z.groupby('treaty_id');t=g[['family_id','treaty_name','year','split']+sourcecols].first()
    t[cols]=g[cols].mean();t['retained_tokens']=g.retained_tokens.sum();t=t.reset_index()
    matches=pd.read_csv(VAL_OUT/'desta_matches_preserved.csv')
    data=t.merge(matches[['treaty_id','depth_index','year','sha256','date_signed']].rename(columns={'year':'DESTA_matched_year','sha256':'DESTA_original_XML_sha256','date_signed':'DESTA_original_source_date_signed'}),on='treaty_id',how='inner',validate='one_to_one')
    data['exact_original_XML_version_match']=(data.source_sha256.eq(data.DESTA_original_XML_sha256)&data.source_origin.eq('ToTA_structured_XML'))
    data['same_version_supplied_year_conflict']=data.year.ne(data.DESTA_matched_year)
    data['same_version_supplied_date_conflict']=data.event_date.ne(data.DESTA_original_source_date_signed)
    data[['treaty_id','family_id','year','DESTA_matched_year','event_date','DESTA_original_source_date_signed','source_sha256','DESTA_original_XML_sha256','exact_original_XML_version_match','same_version_supplied_year_conflict','same_version_supplied_date_conflict']].to_csv(VAL_OUT/'desta_version_link_audit.csv',index=False)
    excluded=data.loc[~data.exact_original_XML_version_match].copy()
    if len(excluded):excluded['exclusion_reason']='Original ToTA ID/source hash correspondence failed; no automatic label inheritance'
    data=data.loc[data.exact_original_XML_version_match].copy()
    excluded.to_csv(VAL_OUT/'desta_version_exclusions.csv',index=False)
    present=set(data.treaty_id);missing=matches.loc[~matches.treaty_id.isin(present)].copy()
    missing.to_csv(VAL_OUT/'desta_original_matches_not_analyzed.csv',index=False)
    data.to_csv(VAL_OUT/'desta_analysis_cohort.csv',index=False)
    y=data.depth_index.to_numpy(float)
    if not np.isfinite(y).all() or not ((y>=0)&(y<=7)).all():raise ValueError('Invalid original DESTA depth labels')
    tr,va,te=[data.split.eq(s).to_numpy() for s in ['train','validation','test']]
    if not all([tr.sum()>=5,va.sum()>=2,te.sum()>=2]):raise ValueError('Insufficient DESTA split support; report cohort only')
    base=np.column_stack([data.year.to_numpy(float)-1995,np.log1p(data.retained_tokens)])
    topic=data[cols].to_numpy(float);preds={};rows=[];tuning=[]
    for name,features in [('year_length',base),('topics_only',topic),('year_length_topics',np.column_stack([base,topic]))]:
        candidates=[]
        for alpha in [.1,1.,10.,100.]:
            model=make_pipeline(StandardScaler(),Ridge(alpha=alpha)).fit(features[tr],y[tr])
            mae=float(mean_absolute_error(y[va],model.predict(features[va])));candidates.append((mae,alpha))
            tuning.append({'features':name,'alpha':alpha,'validation_mae':mae})
        best,bestalpha=min(candidates);model=make_pipeline(StandardScaler(),Ridge(alpha=bestalpha)).fit(features[tr|va],y[tr|va])
        pred=model.predict(features[te]);preds[name]=pred
        rho=float(spearmanr(y[te],pred).statistic)
        rows.append({'features':name,'selected_alpha':bestalpha,'validation_mae':best,
            'test_mae':float(mean_absolute_error(y[te],pred)),'test_spearman':rho,
            'n_train':int(tr.sum()),'n_validation':int(va.sum()),'n_test':int(te.sum())})
    pd.DataFrame(rows).to_csv(VAL_OUT/'desta_prediction_v3.csv',index=False);pd.DataFrame(tuning).to_csv(VAL_OUT/'desta_alpha_tuning.csv',index=False)
    held=data.loc[te,['treaty_id','family_id','treaty_name','year','depth_index','retained_tokens']].copy()
    for name,pred in preds.items():held['pred_'+name]=pred
    held.to_csv(VAL_OUT/'desta_heldout_predictions.csv',index=False)
    contrast=bootstrap_difference(np.abs(y[te]-preds['year_length_topics'])-np.abs(y[te]-preds['year_length']),held.family_id)
    result={'analysis':'V3 DESTA version-matched depth prediction; benchmark theta only',
        'original_crosswalk_records':len(matches),'analyzed_matched_versions':len(data),
        'version_exclusions':len(excluded),'representation':'equal benchmark-eligible article theta within treaty',
        'exact_version_gate':'Original ToTA treaty_id AND original XML SHA256; no family/name transfer',
        'same_version_supplied_year_conflicts_retained':int(data.same_version_supplied_year_conflict.sum()),
        'same_version_supplied_date_conflicts_retained':int(data.same_version_supplied_date_conflict.sum()),
        'model_metadata_sha256':sha_file(str(detm_prefix)+'_metadata.json'),
        'metrics':rows,'contrast_topics_added_MAE':contrast,'prediction_clipping':False,
        'limits':'Association and incremental prediction; not legal force, causal effect or human topic validation'}
    dump('desta_prediction_contrast_v3.json',result);return result

def worksheet(full_outputs):
    d,x,e=load();eligible=asbool(d.eligible_primary);rng=np.random.default_rng(SEED)
    modelpath=Path(full_outputs);metapath=modelpath.with_name(modelpath.name[:-len('_outputs.npz')]+'_metadata.json')
    modelmeta=json.loads(metapath.read_text())
    if modelmeta.get('mode')!='full' or modelmeta.get('k')!=16 or modelmeta.get('seed')!=0 or modelmeta.get('epoch_completed')!=150 or modelmeta.get('status') not in {'complete','completed'}:
        raise ValueError('Review reference key requires completed primary fullK16seed0; blank human labels stay uncompleted')
    sample=[];population={}
    for period in range(6):
        pool=d.loc[eligible&d.period.eq(period).to_numpy()]
        treaties=np.sort(pool.treaty_id.unique());chosen=rng.choice(treaties,min(40,len(treaties)),replace=False)
        for treaty in chosen:
            rows=pool.index[pool.treaty_id.eq(treaty)].to_numpy();chosen_row=int(rng.choice(rows));sample.append(chosen_row)
            probability=min(40,len(treaties))/len(treaties)/len(rows)
            population[chosen_row]={'period_population_treaties':len(treaties),
                'population_primary_articles_in_treaty':len(rows),
                'article_inclusion_probability':probability,'inverse_article_inclusion_weight':1/probability,
                'period_treaty_mean_weight':len(treaties)/min(40,len(treaties))}
    sample=np.array(sample)[rng.permutation(len(sample))];selected=d.iloc[sample].copy()
    text={}
    wanted=set(selected.doc_id)
    with (ROOT/'data/articles_all.jsonl').open() as f:
        for line in f:
            j=json.loads(line)
            if j['doc_id'] in wanted:text[j['doc_id']]=j['text']
    cols=[c for c in ['doc_id','treaty_id','family_id','treaty_name','year','chapter','article','article_title','source','source_page_start','source_page_end'] if c in d]
    w=selected[cols].copy();w.insert(0,'review_case_id',[f'V3REV{i+1:03d}' for i in range(len(w))]);w['full_article_text']=w.doc_id.map(text)
    if w.full_article_text.isna().any():raise ValueError('Missing full review article text')
    fields=['reviewer_id','primary_policy_domain','secondary_policy_domain','primary_legal_function','interpretive_confidence_1_to_5','evidence_span_or_paragraph','comments']
    for f in fields:w[f]=''
    w.to_csv(VAL_OUT/'blinded_review_240.csv',index=False,encoding='utf-8-sig')
    z=np.load(full_outputs)
    if not np.array_equal(z['doc_ids'].astype(str),d.doc_id.to_numpy(str)):raise ValueError('Review key model alignment failure')
    key=w[['review_case_id','doc_id','treaty_id']].copy();key['period']=selected.period.to_numpy();key['automatic_dominant_topic']=np.argmax(z['theta'][sample],axis=1)+1
    for c in next(iter(population.values())):key[c]=[population[int(i)][c] for i in sample]
    for k in range(z['theta'].shape[1]):key[f'T{k+1:02d}']=z['theta'][sample,k]
    key.to_csv(VAL_OUT/'separate_model_reference_key.csv',index=False,encoding='utf-8-sig')
    result={'status':'UNCOMPLETED_HUMAN_REVIEW_WORKSHEET','human_ratings_completed':0,'agreement_statistic':None,
        'seed':SEED,'sampled_articles':len(w),'distinct_treaties':int(w.treaty_id.nunique()),
        'per_period':{str(i):int(np.sum(selected.period.to_numpy()==i)) for i in range(6)},
        'sampling':'Up to40 distinct treaties uniformly then1 article uniformly per period; no replacement within period; census of treaties if fewer40',
        'review_fields_blank':True,'text_truncated':False,'automatic_reference_is_not_ground_truth':True}
    dump('expert_review_sampling_manifest.json',result)
    (VAL_OUT/'EXPERT_REVIEW_README.txt').write_text('UNCOMPLETED HUMAN REVIEW WORKSHEET\nNo human ratings or agreement statistics have been produced. Keep separate_model_reference_key.csv away from reviewers. Automatic dominant topics/theta are provisional model references, not truth. The worksheet includes full text and source identity but no automatic labels; document identity is not blinded. Report actual reviewer qualifications, independent coding and reconciliations only after they occur. Use appropriate inclusion weights for corpus-wide estimates; this is period-stratified treaty-first sampling.\n')
    return result

def validate_main(argv):
    p=argparse.ArgumentParser(prog='corpus.py validate');p.add_argument('--mode',required=True,choices=['audit','halves','similarity','completion','periods','external','worksheet'])
    p.add_argument('--detm-prefix');p.add_argument('--lda-model');p.add_argument('--full-outputs');p.add_argument('--expected-models',type=int);a=p.parse_args(argv);VAL_OUT.mkdir(parents=True,exist_ok=True)
    if a.mode=='audit':result=audit(a.expected_models)
    elif a.mode=='halves':result=halves()
    elif a.mode=='similarity':result=similarity()
    elif a.mode=='completion':result=completion(a.detm_prefix,a.lda_model)
    elif a.mode=='periods':result=period_scores()
    elif a.mode=='external':result=external(a.detm_prefix)
    else:result=worksheet(a.full_outputs)
    print(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False))

def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root',default=str(ROOT),help='study folder (default: v3_0 next to this file)')
    ap.add_argument('command',choices=['prepare','recover-scans','validate'])
    ap.add_argument('args',nargs=argparse.REMAINDER)
    a=ap.parse_args()
    {'prepare':prepare_main,'recover-scans':recover_main,'validate':validate_main}[a.command](a.args)

if __name__=='__main__':
    main()
