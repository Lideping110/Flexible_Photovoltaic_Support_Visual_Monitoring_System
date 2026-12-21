-- Run after monitoring_schema_postgresql.sql on a disposable database. All fixtures roll back.
BEGIN;
SET LOCAL search_path = monitoring, pg_catalog;
CREATE TABLE smoke_result_partition PARTITION OF analysis_result FOR VALUES FROM ('2099-01-01') TO ('2099-02-01');
DO $$
DECLARE
  s uuid := '00000000-0000-0000-0000-000000000001'; a uuid := '00000000-0000-0000-0000-000000000002';
  v uuid := '00000000-0000-0000-0000-000000000003'; r uuid := '00000000-0000-0000-0000-000000000004';
  u uuid := '00000000-0000-0000-0000-000000000005'; rr uuid := '00000000-0000-0000-0000-000000000006';
  sess uuid := '00000000-0000-0000-0000-000000000007'; result uuid := '00000000-0000-0000-0000-000000000008';
  rule uuid := '00000000-0000-0000-0000-000000000009'; alarm uuid := '00000000-0000-0000-0000-000000000010';
  s2 uuid := '00000000-0000-0000-0000-000000000011';
  img uuid := '00000000-0000-0000-0000-000000000012'; proof uuid := '00000000-0000-0000-0000-000000000013';
  contact uuid := '00000000-0000-0000-0000-000000000014'; sent uuid := '00000000-0000-0000-0000-000000000015';
  d date := '2099-01-02'; t timestamptz := '2099-01-02 01:00:00+00';
BEGIN
  INSERT INTO site (id,code,name) VALUES (s,'smoke','Smoke'),(s2,'other','Other');
  INSERT INTO area VALUES (a,s,'a','Area');
  INSERT INTO video_source(id,site_id,kind,label,identity_key,main_endpoint) VALUES(v,s,'camera','Cam','device:1','rtsp://example.invalid/stream');
  BEGIN
    INSERT INTO video_route(id,site_id,area_id,source_id,code,view_key,branch) VALUES(r,s2,a,v,'r','front','pole');
    RAISE EXCEPTION 'cross-site route accepted';
  EXCEPTION WHEN foreign_key_violation THEN NULL; END;
  INSERT INTO video_route(id,site_id,area_id,source_id,code,view_key,branch) VALUES(r,s,a,v,'r','front','pole');
  INSERT INTO calibration_version(route_id,version,image_width,image_height,params,created_by) VALUES(r,1,1920,1080,'{}','smoke');
  INSERT INTO config_version(route_id,version,calibration_version_no,state,params,edited_by,published_by,published_at) VALUES(r,1,1,'published','{}','smoke','smoke',t);
  INSERT INTO route_subject(route_id,site_id,subject_key,kind) VALUES(r,s,'P1','pole');
  INSERT INTO route_target_map(route_id,config_no,subject_key,expected_pid) VALUES(r,1,'P1','P1');
  INSERT INTO analysis_run(id,site_id,request_key,request_hash,requested_by) VALUES(u,s,'request','hash','smoke');
  INSERT INTO run_route(id,site_id,run_id,route_id,config_no,state) VALUES(rr,s,u,r,1,'running');
  INSERT INTO run_source(id,site_id,run_route_id,route_id,config_no,session_no,opened_at,time_basis) VALUES(sess,s,rr,r,1,1,t,'live_capture');
  INSERT INTO analysis_result(bucket_day,id,session_id,route_id,config_no,subject_key,kind,seq,event_at,quality,metrics)
    VALUES(d,result,sess,r,1,'P1','pole_measurement',1,t,'valid','{"delta_lr_deg":3.2}');
  BEGIN
    INSERT INTO analysis_result(bucket_day,id,session_id,route_id,config_no,subject_key,kind,seq,event_at,quality)
      VALUES(d,img,sess,r,1,'P1','pole_measurement',1,t,'valid');
    RAISE EXCEPTION 'duplicate observation accepted';
  EXCEPTION WHEN unique_violation THEN NULL; END;
  INSERT INTO evaluation_job(bucket_day,result_id,session_id,subject_key,site_id) VALUES(d,result,sess,'P1',s);
  INSERT INTO rule_version(id,route_id,config_no,subject_key,rule_key,event_type,result_kind,metric_key,unit,severity,comparison,trip_threshold,clear_threshold)
    VALUES(rule,r,1,'P1','tilt','tilt_lr','pole_measurement','delta_lr_deg','deg','warning','abs_gte',3,2);
  INSERT INTO alarm_state(session_id,rule_id,route_id,config_no,subject_key) VALUES(sess,rule,r,1,'P1');
  INSERT INTO alarm_event(id,site_id,session_id,rule_id,subject_key,trigger_day,trigger_result_id,state,opened_at,measured_value,threshold_snapshot,description)
    VALUES(alarm,s,sess,rule,'P1',d,result,'open',t,3.2,3,'Tilt threshold exceeded');
  INSERT INTO asset(id,site_id,purpose,state,media_type,sha256,byte_count,object_key) VALUES(img,s,'alarm_image','ready','image/jpeg',repeat('0',64),1,'smoke/image.jpg');
  INSERT INTO alarm_evidence(id,site_id,alarm_id,role,asset_id,state) VALUES(proof,s,alarm,'annotated',img,'ready');
  INSERT INTO contact_binding(id,site_id,label,channel,destination_ref,verified_at) VALUES(contact,s,'Customer','wechat','binding-ref',t);
  INSERT INTO delivery(id,site_id,alarm_id,evidence_id,binding_id,request_key,request_hash,payload_snapshot,approved_by,state)
    VALUES(sent,s,alarm,proof,contact,'send-1','hash','{}','operator','pending');
  BEGIN
    INSERT INTO delivery(id,site_id,alarm_id,evidence_id,binding_id,request_key,request_hash,payload_snapshot,approved_by,state)
      VALUES(img,s,alarm,proof,contact,'send-1','hash','{}','operator','pending');
    RAISE EXCEPTION 'duplicate delivery request accepted';
  EXCEPTION WHEN unique_violation THEN NULL; END;
  BEGIN
    DELETE FROM analysis_result WHERE bucket_day=d AND id=result;
    RAISE EXCEPTION 'referenced result deleted';
  EXCEPTION WHEN foreign_key_violation THEN NULL; END;
END $$;
ROLLBACK;
