// CPU MuJoCo stepping for Sesame. Each worker has private mjData. This uses
// the same velocity-limited PD as open_loop_physics.replay, every 0.5 ms.
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <mujoco/mujoco.h>

int linked_version(void) { return mj_version(); }

static inline double clip(double x, double lo, double hi) {
    return fmin(hi, fmax(lo, x));
}

// Input and output in board order, degrees. lo / hi / rate are in 0.1 deg ticks.
void project(const double *request, const double *initial, const double *limits,
             double *output, int count, int frames) {
    for (int i = 0; i < count; i++) {
        double last[8], lo[8], hi[8], q[8];
        for (int j=0; j<8; j++) last[j] = nearbyint(10.0*initial[8*i+j]);
        for (int t=0; t<frames; t++) {
            const int s = (i*frames+t)*8;
            for (int j=0; j<8; j++) {
                lo[j] = fmax(limits[j],last[j]-limits[16]);
                hi[j] = fmin(limits[8+j],last[j]+limits[16]);
                q[j] = clip(nearbyint(request[s+j]*10.0),lo[j],hi[j]);
            }
            for (int f=0; f<=4; f+=4) {
                const int r=f+1;
                const double gap=limits[17];
                if (q[f]-q[r]<gap) {
                    const double x=nearbyint(0.5*(q[f]+q[r]+gap));
                    q[f]=clip(x,fmax(lo[f],lo[r]+gap),fmin(hi[f],hi[r]+gap));
                    q[r]=q[f]-gap;
                }
            }
            for (int j=0; j<8; j++) {
                last[j]=q[j];
                output[s+j]=q[j]/10.0;
            }
        }
    }
}

int simulate(const mjModel **model, mjData **data, const double *params,
             const int *feet, const double *goals, double *states, int batch,
             int frames, int substeps, int threads, int details) {
    int errors=0;
    #pragma omp parallel for schedule(static) num_threads(threads) reduction(+:errors) if(threads>1)
    for (int i=0; i<batch; i++) {
        const mjModel *m=model[i];
        mjData *d=data[i];
        const double *p=params+i*11;
        const double kp=p[0], stall=p[1], vmax=p[2];
        const double begin=d->time;
        for (int t=0; t<frames; t++) {
            const double *target=goals+(i*frames+t)*8;
            for (int n=0; n<substeps; n++) {
                for (int j=0; j<8; j++) {
                    const double vel=d->qvel[6+j];
                    const double effort=kp*(target[j]-p[3+j]-d->qpos[7+j])-0.0025*vel;
                    const double speed=clip(vel/vmax,-2.,2.);
                    d->qfrc_applied[6+j]=clip(effort,fmax(-stall,stall*(-1.-speed)),
                                             fmin(stall,stall*(1.-speed)));
                }
                mj_step(m,d);
            }
            double *out=states+(i*frames+t)*46;
            memcpy(out,d->qpos,15*sizeof(double));
            memcpy(out+15,d->qvel,14*sizeof(double));
            if (details) {
                mj_forward(m,d);
                for(int k=0; k<4; k++)
                    memcpy(out+29+3*k,d->geom_xpos+3*feet[k],3*sizeof(double));
                memset(out+41,0,sizeof(double)*5);
                for(int c=0; c<d->ncon; c++) {
                    const mjContact *con=d->contact+c;
                    if (con->geom[0]!=feet[4] && con->geom[1]!=feet[4]) continue;
                    const int other=con->geom[0]==feet[4]?con->geom[1]:con->geom[0];
                    double force[6];
                    mj_contactForce(m,d,c,force);
                    if(force[0]>.01) {
                        int k=0;
                        while(k<4 && feet[k]!=other) k++;
                        out[41+k]=1.;
                    }
                }
            }
        }
        if (fabs(d->time-begin-frames*substeps*m->opt.timestep)>1e-7) errors++;
        for (int j=0; j<mjNWARNING; j++) if (d->warning[j].number) errors++;
    }
    return errors;
}
