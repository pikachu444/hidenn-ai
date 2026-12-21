// Total Lagrangian internal force, uncoupled Neo-Hookean W(C10,D1).
// Indices are shared by every quadrature point of one element.
#include <math.h>
#include <stdint.h>
double neo3d(int ne, int nq, int ns, const int32_t *id, const double *g,
             const double *w, const double *u, double *out,
             double c10, double d1, double *energy) {
    double minJ = INFINITY, sum = 0;
    for (int e=0; e<ne; e++, id+=ns) {
        for (int q=0; q<nq; q++, g+=3*ns, w++) {
            double F[9]={1,0,0,0,1,0,0,0,1}, A[9], P[9];
            for (int k=0; k<ns; k++) {
                const double *v = u+3*id[k], *b = g+3*k;
                for (int i=0; i<3; i++)
                    for (int j=0; j<3; j++) F[3*i+j] += v[i]*b[j];
            }
            for (int i=0; i<3; i++) {
                const double *a=F+3*((i+1)%3), *b=F+3*((i+2)%3);
                A[3*i]   = a[1]*b[2]-a[2]*b[1];
                A[3*i+1] = a[2]*b[0]-a[0]*b[2];
                A[3*i+2] = a[0]*b[1]-a[1]*b[0];
            }
            double J=F[0]*A[0]+F[1]*A[1]+F[2]*A[2];
            if (!(J>0) || !isfinite(J)) return -1;
            minJ=fmin(minJ,J);
            double I=0;
            for (int k=0;k<9;k++) I+=F[k]*F[k];
            double a=pow(J,-2./3.), b=2*c10*a, c=2*(J-1)/d1-b*I/(3*J);
            sum+=*w*(c10*(a*I-3)+(J-1)*(J-1)/d1);
            for (int k=0;k<9;k++) P[k]=*w*(b*F[k]+c*A[k]);
            for (int k=0;k<ns;k++) {
                const double *d=g+3*k;
                double *f=out+3*id[k];
                for (int j=0;j<3;j++)
                    f[j]+=P[3*j]*d[0]+P[3*j+1]*d[1]+P[3*j+2]*d[2];
            }
        }
    }
    *energy+=sum;
    return minJ;
}
